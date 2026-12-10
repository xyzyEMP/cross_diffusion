"""Convert the full ModularNeighborhood ANYmal corpus using the archived 8 m task protocol."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import numpy as np

from datasets.head_tartan_transfer import corridor_inputs
from datasets.paired_transfer_dataset import INPUT_KEYS
from datasets.tartanground.aligned_future import aligned_future
from evaluation.native_navigation import NavigationMap, RouteUnavailable, corridor_features


MAP_NAME = "ModularNeighborhood"
REFERENCE = "observed_lcam_front"


def raw_state(raw_dir, scenario_path):
    poses = np.loadtxt(raw_dir / "pose_lcam_front.txt")
    meta = json.loads((raw_dir / f"{raw_dir.name}_metadata.json").read_text())
    with scenario_path.open("rb") as stream:
        scenario = pickle.load(stream)
    info = scenario["metadata"]
    state = scenario["tracks"][str(info["sdc_id"])]["state"]
    n = len(poses)
    if (scenario["id"] != f"anymal_{raw_dir.name}" or info["reference_point"] != REFERENCE
            or info["base_extrinsic"] is not None or poses.shape != (meta["num_poses"], 7)
            or not np.isfinite(poses).all() or not np.all(state["valid"])):
        raise ValueError(f"{raw_dir.name}: raw pose, track or reference point mismatch")
    np.testing.assert_array_equal(state["source_frame_index"], np.arange(n))
    np.testing.assert_array_equal(state["source_pose_ned_xyzw"], poses)
    np.testing.assert_allclose(info["ts"], np.arange(n) * .1, atol=2e-5, rtol=0)
    return state


def read_inputs(path, observation, origin, yaw):
    with np.load(observation, allow_pickle=False) as observed:
        np.testing.assert_allclose(observed["origin_xy_nwu"], origin, rtol=0, atol=1e-6)
        np.testing.assert_allclose(observed["origin_heading_nwu"], yaw, rtol=0, atol=1e-6)
    with np.load(path, allow_pickle=False) as inputs:
        # Only the base observation is anchored to this real source frame.
        return {key: inputs[key + ".value"] for key in sorted(INPUT_KEYS)}


def convert_trajectory(raw_dir, scenario_path, options, previous, config, future_window):
    state = raw_state(raw_dir, scenario_path)
    poses, headings = state["position"], state["heading"]
    navigation = None
    rows = []
    for step in range(20, len(poses), 10):
        sample = f"anymal_{raw_dir.name}_{step:06d}"
        row = dict(sample_id=sample, trajectory_id=raw_dir.name, current_step=step)
        rows.append(row)
        old = previous.get(sample)
        try:
            truth, frames, arc = future_window(state, step)
        except ValueError as error:
            if str(error) != "remaining_source_arc_below_8m" or old is not None:
                raise
            row.update(status="tail", reason="remaining_source_arc_below_8m")
            continue

        row.update(end_source_frame=int(frames[-1]), goal_xy_nwu=truth[-1, :2].tolist())
        origin, yaw = poses[step, :2], float(headings[step])
        if old is not None:
            if (old["scenario_id"] != f"anymal_{raw_dir.name}" or old["current_step"] != step
                    or old["end_source_frame"] != frames[-1] or old["future_points"] != len(frames)
                    or old["status"] not in ("ok", "route_failure")):
                raise ValueError(f"{sample}: source task identity or horizon mismatch")
            np.testing.assert_allclose(old["goal_xy_nwu"], truth[-1, :2], rtol=0, atol=1e-6)
            np.testing.assert_allclose(old["first_crossing_arc_m"], arc[-1], rtol=0, atol=1e-6)

        input_path = options.inputs / f"{sample}.npz"
        if old is not None and old["status"] == "ok" and input_path.is_file():
            inputs = read_inputs(input_path, options.legacy_run / "observations" / input_path.name,
                                 origin, yaw)
            feature_source = "archived_observation"
        else:
            if navigation is None:
                navigation = NavigationMap(options.legacy_run / "data")
            try:
                route, widths, _ = navigation.route(origin, truth[-1, :2], radius=60.)
            except RouteUnavailable as error:
                if old is not None and (old["status"] != "route_failure" or old["reason"] != str(error)):
                    raise ValueError(f"{sample}: route outcome differs from archived task") from error
                row.update(status="route_failure", reason=str(error))
                continue
            if old is not None and old["status"] == "route_failure":
                raise ValueError(f"{sample}: archived failed route is now reachable")
            maps, _ = corridor_features(route, widths, origin, yaw)
            inputs = corridor_inputs(maps["point_position"], maps["point_vector"], config)
            feature_source = "regenerated_route"

        future, valid = aligned_future(truth, origin, yaw)
        if np.any(inputs["neighbor_agents_past"]):
            raise ValueError(f"{sample}: this single-agent adapter has no neighbor future labels")
        filename = f"{MAP_NAME}_{sample}.npz"
        with (options.output / "data" / filename).open("xb") as stream:
            np.savez_compressed(stream, **inputs, map_name=MAP_NAME, token=sample,
                                ego_agent_future=future, ego_future_valid_mask=valid,
                                neighbor_agents_future=np.zeros((config.agent_num, 80, 3), np.float32))
        row.update(status="ok", file=filename, valid_frames=int(valid.sum()),
                   origin_xy_nwu=origin.tolist(), origin_heading_nwu=yaw, feature_source=feature_source)
    return rows


def write_jsonl(path, rows):
    with path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-root", "scenario-root", "legacy-run", "inputs", "args", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    options = parser.parse_args()
    if options.workers < 1:
        parser.error("workers must be positive")
    config = SimpleNamespace(**json.loads(options.args.read_text()))
    if (config.time_len, config.future_len) != (21, 80):
        raise ValueError("Expected DP dimensions for 21 observed and 80 future frames")
    sys.path.insert(0, str(options.legacy_run / "source"))
    from head_tartan.distance import future_window

    previous = {}
    with (options.legacy_run / "tasks.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            sample = record["sample_id"]
            if sample in previous:
                raise ValueError(f"Duplicate archived task: {sample}")
            previous[sample] = record
    raw_dirs = sorted(path for path in (options.raw_root / "Data_anymal").iterdir() if path.is_dir())
    if [p.name for p in raw_dirs] != [f"P{i}" for i in range(2000, 2024)]:
        raise ValueError("Expected full ModularNeighborhood ANYmal trajectories P2000 through P2023")
    with (options.scenario_root / "dataset_mapping.pkl").open("rb") as stream:
        mapping = pickle.load(stream)
    paths = [f"sd_tartanground_1_anymal_{p.name}.pkl" for p in raw_dirs]
    if set(paths) != {name for name in mapping if name.startswith("sd_tartanground_1_anymal_")}:
        raise ValueError("Raw ANYmal trajectories and ScenarioNet index differ")

    options.output.mkdir(parents=True, exist_ok=False)
    (options.output / "data").mkdir()
    with ThreadPoolExecutor(max_workers=options.workers) as pool:
        jobs = [pool.submit(convert_trajectory, p, options.scenario_root / mapping[name] / name,
                            options, previous, config, future_window) for p, name in zip(raw_dirs, paths)]
        groups = [job.result() for job in jobs]
    rows = [row for group in groups for row in group]
    sample_ids = {row["sample_id"] for row in rows}
    if len(sample_ids) != len(rows) or previous.keys() - sample_ids:
        raise ValueError("Source candidate identities overlap or archived tasks lack raw anchors")
    success = [r for r in rows if r["status"] == "ok"]
    files = [r["file"] for r in success]
    if not files or set(files) != {p.name for p in (options.output / "data").iterdir()}:
        raise ValueError("Produced windows and data directory differ")
    write_jsonl(options.output / "coverage.jsonl", rows)
    write_jsonl(options.output / "route_failures.jsonl", (r for r in rows if r["status"] == "route_failure"))
    write_jsonl(options.output / "tails.jsonl", (r for r in rows if r["status"] == "tail"))
    (options.output / "manifest.json").write_text(json.dumps(files, indent=2) + "\n")
    summary = dict(
        command=sys.argv, reference_point=REFERENCE, coordinate="local x forward, y left, yaw relative",
        nominal_hz=10, measured_timestamps=False, first_anchor=20, frame_stride=10,
        goal="first recorded future frame reaching 8 m cumulative XY distance",
        horizon="up to 80 actual frames through the task goal; zero padding excluded by ego_future_valid_mask",
        inputs={k: str(getattr(options, k)) for k in ("raw_root", "scenario_root", "legacy_run", "inputs", "args")},
        candidates=len(rows), status_counts=dict(Counter(r["status"] for r in rows)),
        feature_sources=dict(Counter(r["feature_source"] for r in success)),
        valid_frame_counts=dict(Counter(r["valid_frames"] for r in success)),
        per_trajectory={p.name: dict(Counter(r["status"] for r in group)) for p, group in zip(raw_dirs, groups)})
    (options.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["status_counts"]), flush=True)


if __name__ == "__main__":
    main()
