"""Fixed-goal DP evaluation on native head-tartan maps and frozen task IDs."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import multiprocessing
from pathlib import Path
import pickle
import time

import numpy as np
import torch

from datasets.head_tartan_transfer import corridor_inputs
from engine.training_utils import publish
from evaluation.metrics_navigation import aggregate, episode_metrics
from evaluation.native_navigation import NavigationMap, RouteUnavailable, corridor_features
from scripts.evaluate import controller_segment, MAX_ACTIONS, ACTION_DISTANCE_M, SUCCESS_DISTANCE_M


TASK_COUNTS = {
    "support": {"anymal_P2011": 2, "anymal_P2000": 1, "anymal_P2006": 2},
    "val": {"anymal_P2013": 112, "anymal_P2022": 110},
    "test": {"anymal_P2007": 121, "anymal_P2010": 121, "anymal_P2014": 121,
             "anymal_P2016": 116, "anymal_P2019": 118},
}


def validate_native_map(navigation):
    encoding = {"0": "unknown", "1": "free_ground_or_driveway", "2": "low_plant",
                "3": "inflated_obstacle", "4": "natural_landscape"}
    if (not math.isclose(navigation.resolution, .1, rel_tol=0, abs_tol=1e-9)
            or navigation.metadata.get("state_encoding") != encoding
            or navigation.metadata.get("robot_radius_m") != .35):
        raise ValueError("Transfer evaluation requires the native 0.1m, 0.35m-inflated map encoding")


def load_native_tasks(manifest, scenario_root, split, with_ground_truth=False):
    rows = [json.loads(line) for line in Path(manifest).read_text().splitlines() if line.strip()]
    if split == "support":
        if {row["sample_id"] for row in rows} != {
                "dog_000431", "dog_000433", "dog_000446", "dog_000466", "dog_000467"}:
            raise ValueError("Manifest does not contain the frozen five support tasks")
        rows = [{**row, "scenario_id": "anymal_" + Path(row["source_pose"]).parent.name}
                for row in rows]
    if Counter(row["scenario_id"] for row in rows) != Counter(TASK_COUNTS[split]):
        raise ValueError(f"Manifest does not contain the frozen {split} task population")
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Task sample IDs must be unique")
    scenario_root = Path(scenario_root)
    with (scenario_root / "dataset_mapping.pkl").open("rb") as stream:
        mapping = pickle.load(stream)
    scenarios = {}
    for scenario_id in TASK_COUNTS[split]:
        names = [name for name in mapping if name == scenario_id or Path(name).stem == scenario_id
                 or Path(name).stem.endswith("_" + scenario_id)]
        if len(names) != 1:
            raise ValueError(f"Expected one mapped source scenario for {scenario_id}")
        path = scenario_root / mapping[names[0]] / names[0]
        with path.open("rb") as stream:
            scenario = pickle.load(stream)
        scenarios[scenario_id] = scenario["tracks"][str(scenario["metadata"]["sdc_id"])]["state"]
    result = []
    for row in rows:
        state = scenarios[row["scenario_id"]]
        step = row["current_step"]
        if type(step) is not int or not 20 <= step < len(state["position"]):
            raise ValueError(f"Invalid observed entry frame: {row['sample_id']}")
        if not np.asarray(state["valid"][step - 20:step + 1], dtype=bool).all():
            raise ValueError(f"Invalid observed history: {row['sample_id']}")
        start = np.asarray(state["position"][step, :2], dtype=float)
        yaw = float(state["heading"][step])
        goal = np.asarray(row["goal_xy_nwu"], dtype=float)
        if start.shape != (2,) or goal.shape != (2,) or not np.isfinite(np.r_[start, goal, yaw]).all():
            raise ValueError(f"Non-finite task pose: {row['sample_id']}")
        task = {**row, "episode_id": row["scenario_id"],
                "start_xy_nwu": start, "start_yaw_nwu": yaw}
        if with_ground_truth:
            end = row["end_source_frame"]
            if type(end) is not int or not step <= end < len(state["position"]):
                raise ValueError(f"Invalid ground-truth end frame: {row['sample_id']}")
            truth = np.asarray(state["position"][step:end + 1, :2], dtype=float)
            if (not np.asarray(state["valid"][step:end + 1], dtype=bool).all()
                    or not np.isfinite(truth).all() or not np.array_equal(truth[-1], goal)):
                raise ValueError(f"Ground truth must be valid and end at the fixed goal: {row['sample_id']}")
            task["ground_truth_xy_nwu"] = truth
        result.append(task)
    return result


def _finish(record, path, shortest, reason, replans, latency, input_failure=None,
            *, collision=False, actions=0):
    goal = np.asarray(record["goal_xy_nwu"])
    metrics = episode_metrics(
        success=reason == "success", collision=collision, shortest_path_m=shortest,
        executed_path=np.asarray(path), initial_goal_distance_m=float(np.linalg.norm(goal - path[0])),
        final_goal_distance_m=float(np.linalg.norm(goal - path[-1])), termination_reason=reason,
    )
    if not math.isfinite(metrics["shortest_path_m"]):
        metrics["shortest_path_m"] = None
    return {**metrics, "sample_id": record["sample_id"], "episode_id": record["episode_id"],
            "final_xy_nwu": np.asarray(path[-1]).tolist(),
            "replans": replans, "actions": actions, "stop_called": reason == "success",
            "mean_inference_s": float(np.mean(latency)) if latency else 0.,
            "included_in_denominator": input_failure is None, "input_failure": input_failure}


def _plan_moves(prediction, origin, rotation, action_distance_m, replan_steps):
    """Follow a single prediction in its original frame, one MOVE at a time."""
    xy = np.asarray(prediction, dtype=float)[:, :2]
    if action_distance_m is None:
        if len(xy) < replan_steps:
            raise ValueError("Prediction shorter than requested frame count")
        for point in xy[:replan_steps] @ rotation + origin:
            yield point[None, :]
        return
    offset = np.zeros(2)
    arc = np.cumsum(np.linalg.norm(np.diff(xy, axis=0, prepend=offset[None]), axis=1))
    for step in range(replan_steps):
        index = np.searchsorted(arc, step * action_distance_m, side="right")
        if step and index == len(xy):
            break
        segment = controller_segment(xy[index:] - offset, max_distance=action_distance_m) + offset
        yield segment @ rotation + origin
        offset = segment[-1]


def native_rollout(record, config, model, navigation, task_index, inference_seed=10000,
                   ground_truth_path=None, action_distance_m=ACTION_DISTANCE_M, replan_steps=1):
    if action_distance_m is None and ground_truth_path is not None:
        raise ValueError("Frame moves require model predictions")
    if action_distance_m is not None and (not math.isfinite(action_distance_m) or action_distance_m <= 0):
        raise ValueError("Action distance must be finite and positive")
    if not isinstance(replan_steps, int) or replan_steps < 1:
        raise ValueError("Replan steps must be a positive integer")
    current = np.asarray(record["start_xy_nwu"], dtype=float).copy()
    goal = np.asarray(record["goal_xy_nwu"], dtype=float)
    yaw = record["start_yaw_nwu"]
    executed, latency = [current.copy()], []
    collision, actions = False, 0
    if (model is None) == (ground_truth_path is None):
        raise ValueError("Provide exactly one of a model or a ground-truth path")
    if ground_truth_path is not None:
        truth = np.asarray(ground_truth_path, dtype=float)
        if (truth.ndim != 2 or truth.shape[1] != 2 or not len(truth)
                or not np.isfinite(truth).all() or not np.array_equal(truth[0], current)
                or not np.array_equal(truth[-1], goal)):
            raise ValueError("Ground-truth path must be finite [N,2] from the task start to its fixed goal")
        truth_arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(truth, axis=0), axis=1))]
        truth_distance = 0.
    else:
        device = next(model.parameters()).device
    try:
        shortest = navigation.reference_length(current, goal)
    except RouteUnavailable as error:
        return _finish(record, executed, float("inf"), "input_failure", 0, [], str(error))
    reason = "timeout"
    pending = iter(())
    for rep in range(MAX_ACTIONS):
        try:
            remaining = navigation.reference_length(current, goal) if rep else shortest
            if remaining < SUCCESS_DISTANCE_M:
                reason = "success"
                actions += 1
                break
            absolute = next(pending, None)
            if absolute is None:
                route, widths, _ = navigation.route(current, goal)
        except RouteUnavailable as error:
            if not rep:
                return _finish(record, executed, shortest, "input_failure", 0, [], str(error))
            reason = "route_failure"
            break
        if absolute is None:
            maps, _ = corridor_features(route, widths, current, yaw)
            if len(maps["point_position"]) > min(config.lane_num, config.route_num):
                raise ValueError(f"Task {record['sample_id']} corridor exceeds the model lane capacity")
            c, s = math.cos(yaw), math.sin(yaw)
            if ground_truth_path is not None:
                started = time.perf_counter()
                index = np.searchsorted(truth_arc, truth_distance, side="right")
                prediction = (truth[index:] - current) @ np.array([[c, -s], [s, c]])
                latency.append(time.perf_counter() - started)
            else:
                arrays = corridor_inputs(maps["point_position"], maps["point_vector"], config)
                inputs = {key: torch.as_tensor(value, device=device).unsqueeze(0) for key, value in arrays.items()}
                inputs = config.observation_normalizer(inputs)
                torch.manual_seed(inference_seed + task_index * 100 + rep)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                started = time.perf_counter()
                with torch.no_grad():
                    _, output = model(inputs)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                latency.append(time.perf_counter() - started)
                prediction = output["prediction"][0, 0]
                if not torch.isfinite(prediction).all():
                    raise ValueError(f"Non-finite prediction for {record['sample_id']}")
                prediction = prediction.cpu().numpy()
            pending = _plan_moves(prediction, current, np.array([[c, s], [-s, c]]),
                                  action_distance_m, replan_steps)
            absolute = next(pending)
        actions += 1
        if navigation.collides(np.vstack((current, absolute))):
            collision = True
            pending = iter(())
            continue
        executed.extend(point.copy() for point in absolute)
        if ground_truth_path is not None:
            truth_distance = min(truth_distance + action_distance_m, truth_arc[-1])
        delta = absolute[-1] - current
        travelled = float(np.linalg.norm(delta))
        current = absolute[-1]
        if travelled > 1e-4:
            yaw = math.atan2(delta[1], delta[0])
    return _finish(record, executed, shortest, reason, len(latency), latency,
                   collision=collision, actions=actions)


def evaluate_native(model, config, records, navigation, seeds, require_complete=True,
                    action_distance_m=ACTION_DISTANCE_M, replan_steps=1):
    if not records or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Evaluation requires tasks and distinct inference seeds")
    was_training = model.training
    model.eval()
    rows = []
    try:
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            for seed in seeds:
                for index, record in enumerate(records):
                    row = native_rollout(record, config, model, navigation, index, seed,
                                         action_distance_m=action_distance_m, replan_steps=replan_steps)
                    row["inference_seed"] = seed
                    rows.append(row)
                    if (index + 1) % 50 == 0 or index + 1 == len(records):
                        print(f"Navigation seed {seed}: {index + 1}/{len(records)} tasks", flush=True)
    finally:
        model.train(was_training)
    valid = [row for row in rows if row["included_in_denominator"]]
    if require_complete and len(valid) != len(rows):
        failed = [row["sample_id"] for row in rows if not row["included_in_denominator"]]
        raise ValueError(f"Incomplete native validation; input failures: {failed}")
    return rows, aggregate(valid) if valid else None


def load_navigation_planner(config, model_args, checkpoint_path, weights, prototype_routing=None,
                           prototype_domain=None):
    from models.diffusion.planner import Diffusion_Planner
    from models.diffusion.prototype_flow import PrototypeFlowPlanner
    from models.diffusion.dp_prototype import DPPrototypePlanner
    from scripts.train_transfer import load_pretrained

    if config.planner not in ("dp", "prototype_flow", "dp_prototype"):
        raise ValueError(f"Unsupported native evaluation planner: {config.planner}")
    if prototype_routing not in (None, "prior", "support_memory"):
        raise ValueError(f"Unknown prototype routing: {prototype_routing}")
    planner_class = {"dp": Diffusion_Planner, "prototype_flow": PrototypeFlowPlanner,
                     "dp_prototype": DPPrototypePlanner}[config.planner]
    model = planner_class(config)
    checkpoint = load_pretrained(model, checkpoint_path, weights, model_args)
    model.to(config.device).eval()
    if prototype_domain is not None:
        if config.planner != "dp_prototype" or getattr(model, "prototype_mode", None) != "paired_shape":
            raise ValueError("Prototype domain override requires a paired_shape dp_prototype checkpoint")
        if prototype_domain not in ("car", "dog"):
            raise ValueError(f"Unknown prototype domain: {prototype_domain}")
        model.prototype_domain = prototype_domain
    if config.planner != "prototype_flow" and (prototype_routing or "support_memory" in checkpoint):
        raise ValueError("Prototype routing requires a prototype_flow checkpoint")
    use_memory = prototype_routing == "support_memory" or (
        prototype_routing is None and "support_memory" in checkpoint)
    if use_memory:
        memory = checkpoint.get("support_memory")
        required = {"scene_features", "prototype_weights", "latent_offsets", "row_weights"}
        if not isinstance(memory, dict) or not required.issubset(memory):
            raise ValueError("Support routing requires an adapted checkpoint with a complete memory")
        model.memory = {key: memory[key].to(config.device) for key in required}
    return model


_native_worker_context = None


def _native_rollout_worker(job):
    global _native_worker_context
    args, position, task_index, seed, record = job
    if _native_worker_context is None:
        from utils.config import Config

        model_args = json.loads(Path(args.args).read_text())
        config = Config(args.args, None)
        config.device = args.device
        model = load_navigation_planner(config, model_args, args.checkpoint,
                                        args.checkpoint_weights, args.prototype_routing,
                                        getattr(args, "prototype_domain", None))
        navigation = NavigationMap(args.map_root)
        validate_native_map(navigation)
        _native_worker_context = model, config, navigation
    model, config, navigation = _native_worker_context
    started = time.perf_counter()
    row = native_rollout(record, config, model, navigation, task_index, seed,
                         action_distance_m=args.action_distance_m, replan_steps=args.replan_steps)
    row["inference_seed"] = seed
    return position, row, time.perf_counter() - started


def evaluate_native_parallel(args, records, seeds, output):
    if not records or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Evaluation requires tasks and distinct inference seeds")
    jobs = ((args, seed_index * len(records) + task_index, task_index, seed, record)
            for seed_index, seed in enumerate(seeds)
            for task_index, record in enumerate(records))
    rows = [None] * (len(records) * len(seeds))
    print(f"Navigation: starting {args.workers} workers for {len(rows)} rollouts", flush=True)
    with (Path(output) / "per_task.jsonl").open("x") as stream:
        with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
            for completed, (position, row, elapsed) in enumerate(
                    pool.imap_unordered(_native_rollout_worker, jobs, chunksize=1), start=1):
                rows[position] = row
                task_index = position % len(records)
                stream.write(json.dumps({**row, "task_index": task_index,
                                         "elapsed_s": elapsed}) + "\n")
                stream.flush()
                print(f"Navigation: {completed}/{len(rows)} rollouts; "
                      f"task_index={task_index} sample={row['sample_id']} "
                      f"seed={row['inference_seed']} reason={row['termination_reason']} "
                      f"actions={row['actions']} elapsed_s={elapsed:.2f}", flush=True)
    valid = [row for row in rows if row["included_in_denominator"]]
    if args.val_manifest is not None and len(valid) != len(rows):
        failed = [row["sample_id"] for row in rows if not row["included_in_denominator"]]
        raise ValueError(f"Incomplete native validation; input failures: {failed}")
    return rows, aggregate(valid) if valid else None


def main():
    from utils.config import Config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--args", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--checkpoint-weights", choices=("model", "ema_state_dict"), required=True)
    parser.add_argument("--prototype-routing", choices=("prior", "support_memory"),
                        help="Override the routing mode inferred from a prototype checkpoint")
    parser.add_argument("--prototype-domain", choices=("car", "dog"),
                        help="Override the domain adapter for a paired_shape checkpoint")
    manifests = parser.add_mutually_exclusive_group(required=True)
    manifests.add_argument("--test-manifest")
    manifests.add_argument("--val-manifest")
    parser.add_argument("--scenario-root", required=True)
    parser.add_argument("--map-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--inference-seed", type=int, default=10000)
    moves = parser.add_mutually_exclusive_group()
    moves.add_argument("--action-distance-m", type=float, default=ACTION_DISTANCE_M,
                       help="Maximum path length per MOVE, in meters")
    moves.add_argument("--move-by-frame", action="store_true",
                       help="Execute one predicted frame per MOVE (nominal 0.1 s)")
    parser.add_argument("--replan-steps", type=int, default=1,
                        help="Maximum MOVEs per prediction. Replan earlier on exhaustion or collision")
    parser.add_argument("--workers", type=int, default=1,
                        help="Independent spawned evaluation processes; each loads its own model and map")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.move_by_frame:
        args.action_distance_m = None
    elif not math.isfinite(args.action_distance_m) or args.action_distance_m <= 0:
        parser.error("--action-distance-m must be finite and positive")
    if args.replan_steps < 1:
        parser.error("--replan-steps must be positive")
    is_validation = args.val_manifest is not None
    model_args = json.loads(Path(args.args).read_text())
    config = Config(args.args, None)
    config.device = args.device
    paired_shape = (config.planner == "dp_prototype"
                    and model_args.get("prototype_mode") == "paired_shape")
    if args.prototype_domain is not None and not paired_shape:
        parser.error("--prototype-domain requires a paired_shape dp_prototype checkpoint")
    actual_prototype_domain = ((args.prototype_domain or "dog") if paired_shape else None)
    if paired_shape:
        args.prototype_domain = actual_prototype_domain
    else:
        del args.prototype_domain
    manifest = args.val_manifest if is_validation else args.test_manifest
    split = "val" if is_validation else "test"
    records = load_native_tasks(manifest, args.scenario_root, split)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    seeds = [11, 23, 47] if is_validation else [args.inference_seed]
    if args.workers == 1:
        model = load_navigation_planner(config, model_args, args.checkpoint,
                                        args.checkpoint_weights, args.prototype_routing,
                                        actual_prototype_domain)
        navigation = NavigationMap(args.map_root)
        validate_native_map(navigation)
        rows, metrics = evaluate_native(model, config, records, navigation, seeds,
                                        require_complete=is_validation,
                                        action_distance_m=args.action_distance_m, replan_steps=args.replan_steps)
    else:
        rows, metrics = evaluate_native_parallel(args, records, seeds, output)
    coverage = sum(row["included_in_denominator"] for row in rows)
    publish(rows, output / "per_task.json", is_json=True)
    publish({"status": "complete" if coverage == len(rows) else "incomplete_inputs",
             "tasks_requested": len(records),
             "tasks_evaluated": len({r["sample_id"] for r in rows if r["included_in_denominator"]}),
             "rollouts_requested": len(rows), "rollouts_evaluated": coverage,
             "metrics_scope": "full" if coverage == len(rows) else "available_subset",
             "micro": metrics, "inference_seeds": seeds,
             **({"prototype_domain": actual_prototype_domain} if paired_shape else {}),
             "arguments": vars(args)},
            output / "summary.json", is_json=True)


if __name__ == "__main__":
    main()
