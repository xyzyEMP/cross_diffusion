"""Evaluate fixed nuPlan scenarios with custom goal-navigation metrics."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean

import hydra
import pytorch_lightning as pl
from nuplan.planning import script as nuplan_script
from nuplan.planning.script.builders.planner_builder import build_planners
from nuplan.planning.script.builders.scenario_building_builder import build_scenario_builder
from nuplan.planning.script.builders.scenario_filter_builder import build_scenario_filter, is_valid_token
from nuplan.planning.utils.multithreading.worker_sequential import Sequential
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from omegaconf import DictConfig, OmegaConf

from evaluation.nuplan_navigation import REPLAN_STEPS, rollout


def read_manifest(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("Scenario manifest must not be empty")
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected a JSON object for every manifest row")
        token, db_path = row.get("token"), row.get("db_path")
        if not is_valid_token(token):
            raise ValueError("Manifest tokens must be 16-digit hexadecimal strings")
        if token in seen:
            raise ValueError(f"Duplicate scenario token: {token}")
        seen.add(token)
        db = Path(db_path) if isinstance(db_path, str) else Path()
        if not db.is_absolute() or db.suffix != ".db" or not db.is_file():
            raise ValueError(f"Manifest db_path must be an existing absolute .db file: {db_path}")
    return rows


def build_scenarios(rows, map_root):
    config_dir = Path(nuplan_script.__file__).parent / "config/simulation"
    with hydra.initialize_config_dir(config_dir=str(config_dir)):
        cfg = hydra.compose(config_name="default_simulation", overrides=[
            "scenario_builder=nuplan", "scenario_filter=one_continuous_log", "worker=sequential"])
    cfg.scenario_builder.map_root = str(Path(map_root).resolve(strict=True))
    cfg.scenario_builder.sensor_root = None
    # This protocol uses the segment's final expert pose as its goal.
    cfg.scenario_filter.remove_invalid_goals = False
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["db_path"]].append(row["token"])
    found = {}
    worker = Sequential()
    for db_path, tokens in grouped.items():
        db = Path(db_path)
        cfg.scenario_builder.data_root = str(db.parent)
        cfg.scenario_builder.db_files = [str(db)]
        cfg.scenario_filter.log_names = [db.stem]
        cfg.scenario_filter.scenario_tokens = tokens
        scenarios = build_scenario_builder(cfg).get_scenarios(build_scenario_filter(cfg.scenario_filter), worker)
        actual = [(s.log_name, s.token) for s in scenarios]
        if sorted(actual) != sorted((db.stem, token) for token in tokens):
            raise ValueError(f"Official builder returned a different set of scenarios for {db}")
        found.update((s.token, s) for s in scenarios)
    return [found[row["token"]] for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario-manifest", required=True)
    parser.add_argument("--map-root", required=True)
    parser.add_argument("--planner-config", required=True, help="nuPlan YAML containing one named planner")
    parser.add_argument("--inference-seed", type=int, required=True)
    parser.add_argument("--goal-radius-m", type=float, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("planner_overrides", metavar="key=value", nargs="*",
                        help="Overrides within the named planner, e.g. ckpt_path=/path/to/model.pt")
    args = parser.parse_args()
    if not math.isfinite(args.goal_radius_m) or args.goal_radius_m <= 0:
        raise ValueError("goal-radius-m must be finite and positive")
    config = OmegaConf.load(args.planner_config)
    if not isinstance(config, DictConfig) or len(config) != 1:
        raise ValueError("A planner config must contain exactly one named planner")
    name = next(iter(config))
    if not isinstance(config[name], DictConfig) or "_target_" not in config[name]:
        raise ValueError(f"Expected a nuPlan planner target under {name}")
    config[name] = OmegaConf.merge(config[name], OmegaConf.from_dotlist(args.planner_overrides))
    resolved_config = OmegaConf.to_container(config, resolve=True)
    rows = read_manifest(args.scenario_manifest)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)

    scenarios = build_scenarios(rows, args.map_root)
    planner, = build_planners(config, scenarios[0])
    if planner.observation_type() != DetectionsTracks:
        raise ValueError("Fast navigation requires a planner that accepts DetectionsTracks")
    pl.seed_everything(args.inference_seed, workers=True)
    metrics = []
    with (output / "per_task.jsonl").open("x") as stream:
        for index, (row, scenario) in enumerate(zip(rows, scenarios)):
            if index and planner.requires_scenario:
                planner, = build_planners(config, scenario)
            result = rollout(scenario, planner, args.goal_radius_m)
            item = {"token": row["token"], "log_name": scenario.log_name,
                    "scenario_type": scenario.scenario_type, **result}
            stream.write(json.dumps(item, allow_nan=False) + "\n")
            stream.flush()
            metrics.append(item)
    summary = {
        "protocol": "nuplan_fast_goal_navigation", "requested": len(rows), "evaluated": len(metrics),
        "arguments": vars(args), "planner": resolved_config, "replan_steps": REPLAN_STEPS,
        "sr": mean(row["success"] for row in metrics),
        "cr": mean(row["collision"] for row in metrics),
        "goal_progress": mean(row["goal_progress"] for row in metrics),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
