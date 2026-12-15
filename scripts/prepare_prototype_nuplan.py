"""Prepare all official Diffusion Planner nuPlan scenario features by log."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from datasets.transforms.nuplan_future import prepare_nuplan_future


_DP = None
_CONFIG = None
_RAW_ROOT = None
_MAP_ROOT = None


def _safe_name(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value) is not None


def _read_logs(path):
    logs = json.loads(Path(path).read_text())
    if not isinstance(logs, list) or not logs:
        raise ValueError("The nuPlan training log list must be a nonempty JSON list")
    if any(not _safe_name(name) for name in logs):
        raise ValueError("The nuPlan training log list contains an empty or unsafe name")
    if len(set(logs)) != len(logs):
        raise ValueError("The nuPlan training log list contains duplicate names")
    return logs


def _index_databases(root, logs):
    wanted = set(logs)
    matches = {name: [] for name in logs}
    for directory, _, files in os.walk(root):
        for filename in files:
            path = Path(directory, filename)
            if path.suffix == ".db" and path.stem in wanted:
                matches[path.stem].append(str(path.resolve(strict=True)))
    missing = [name for name, paths in matches.items() if not paths]
    ambiguous = {name: paths for name, paths in matches.items() if len(paths) > 1}
    if missing or ambiguous:
        raise ValueError(f"nuPlan DB mapping failed: missing={missing[:10]}, ambiguous={dict(list(ambiguous.items())[:10])}")
    return {name: paths[0] for name, paths in matches.items()}


def _git_source_record(root):
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], check=True,
            capture_output=True, text=True,
        ).stdout.strip()
    except subprocess.CalledProcessError:
        return {"path": str(root), "commit": None}
    status = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain"], check=True,
        capture_output=True, text=True,
    ).stdout.splitlines()
    return {"path": str(root), "commit": commit, "dirty": bool(status), "dirty_paths": status}


def _load_dp_source(root):
    sys.path.insert(0, str(root))
    import data_process
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
    from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
    from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
    from diffusion_planner.data_process.data_processor import DataProcessor

    class NuPlanWindowProcessor(DataProcessor):
        def save_to_disk(self, dir, data):
            super().save_to_disk(dir, prepare_nuplan_future(data))

    return data_process, NuPlanScenarioBuilder, ScenarioFilter, SingleMachineParallelExecutor, NuPlanWindowProcessor


def _initialize_worker(dp_root, raw_root, map_root, dimensions):
    global _DP, _CONFIG, _RAW_ROOT, _MAP_ROOT
    _DP = _load_dp_source(dp_root)
    _RAW_ROOT, _MAP_ROOT = raw_root, map_root
    _CONFIG = dimensions


def _process_log(item):
    log_name, db_path, data_root = item
    data_process, builder_type, filter_type, executor_type, processor_type = _DP
    output_dir = Path(data_root, log_name)
    output_dir.mkdir(parents=True, exist_ok=False)

    builder = builder_type(_RAW_ROOT, _MAP_ROOT, None, [db_path], "nuplan-maps-v1.0")
    scenario_filter = filter_type(*data_process.get_filter_parameters(
        num_scenarios_per_type=None,
        limit_total_scenarios=None,
        shuffle=True,
        scenario_tokens=None,
        log_names=[log_name],
    ))
    # The outer pool owns log parallelism; do not create a nested scenario pool.
    scenarios = builder.get_scenarios(scenario_filter, executor_type(use_process_pool=False, max_workers=1))
    filenames = []
    for scenario in scenarios:
        filename = f"{scenario._map_name}_{scenario.token}.npz"
        if not _safe_name(filename[:-4]):
            raise ValueError(f"Unsafe official DP scenario output name: {filename!r}")
        filenames.append(filename)
    if len(set(filenames)) != len(filenames):
        raise ValueError(f"Duplicate map/token output identities in nuPlan log {log_name}")

    config = argparse.Namespace(save_path=str(output_dir), **_CONFIG)
    processor_type(config).work(scenarios)
    actual = {path.name for path in output_dir.iterdir() if path.suffix == ".npz"}
    expected = set(filenames)
    if actual != expected:
        raise ValueError(
            f"DP output mismatch for {log_name}: expected {len(expected)} NPZs, "
            f"found {len(actual)}; missing={sorted(expected - actual)[:5]}, extra={sorted(actual - expected)[:5]}"
        )

    manifest = output_dir / "windows.jsonl"
    with manifest.open("x") as stream:
        for filename in filenames:
            stream.write(json.dumps(f"{log_name}/{filename}") + "\n")
    return {"log": log_name, "windows": len(filenames), "manifest": str(manifest)}


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", help="training log list; defaults to dp-source/nuplan_train.json")
    parser.add_argument("--raw-root", required=True, help="nuPlan trainval DB root")
    parser.add_argument("--map-root", required=True, help="nuPlan map root")
    parser.add_argument("--args", required=True, help="official DP args.json for feature dimensions")
    parser.add_argument("--dp-source", default="/root/Diffusion-Planner", help="official DP source checkout")
    parser.add_argument("--output", required=True, help="new, non-existing run directory")
    parser.add_argument("--workers", type=_positive_int, default=4, help="bounded log-level process count")
    args = parser.parse_args()

    raw_root = Path(args.raw_root).resolve(strict=True)
    map_root = Path(args.map_root).resolve(strict=True)
    dp_root = Path(args.dp_source).resolve(strict=True)
    args_path = Path(args.args).resolve(strict=True)
    logs_path = Path(args.logs or dp_root / "nuplan_train.json").resolve(strict=True)
    if not raw_root.is_dir() or not map_root.is_dir() or not dp_root.is_dir():
        parser.error("raw-root, map-root, and dp-source must be directories")
    logs = _read_logs(logs_path)
    database_paths = _index_databases(raw_root, logs)
    model_args = json.loads(args_path.read_text())
    dimensions = {key: model_args[key] for key in (
        "agent_num", "static_objects_num", "lane_len", "lane_num", "route_len", "route_num"
    )}
    if model_args.get("time_len") != 21 or model_args.get("future_len") != 80:
        parser.error("official DP preprocessing produces time_len=21 and future_len=80 features")
    if any(type(value) is not int or value < 1 for value in dimensions.values()):
        parser.error("DP args.json feature dimensions must be positive integers")
    source = _git_source_record(dp_root)
    output = Path(args.output).absolute()
    if output.exists():
        parser.error(f"output already exists; use a new run directory: {output}")

    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / "dp_source"
    snapshot.mkdir()
    for original in [dp_root / "data_process.py", *(dp_root / "diffusion_planner").rglob("*.py")]:
        copy = snapshot / original.relative_to(dp_root)
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, copy)
    source["snapshot"] = str(snapshot)
    data_root = output / "data"
    data_root.mkdir()
    run = {
        "command": [sys.executable, *sys.argv],
        "logs_path": str(logs_path),
        "source_log_count": len(logs),
        "raw_root": str(raw_root),
        "map_root": str(map_root),
        "dp_source": source,
        "args_path": str(args_path),
        "feature_dimensions": dimensions,
        "workers": args.workers,
        "filter": {
            "scenario_types": None, "scenario_tokens": None, "log_names": "each source log",
            "map_names": None, "scenarios_per_type": None, "total_scenarios": None,
            "timestamp_threshold_s": None, "ego_displacement_minimum_m": None,
            "expand_scenarios": True, "remove_invalid_goals": False, "shuffle": True,
            "ego_start_speed_threshold": None, "ego_stop_speed_threshold": None,
            "speed_noise_tolerance": None,
        },
    }
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n")

    items = [(name, database_paths[name], str(data_root)) for name in logs]
    results = []
    pending = deque()
    item_iter = iter(items)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=get_context("spawn"),
        initializer=_initialize_worker,
        initargs=(str(snapshot), str(raw_root), str(map_root), dimensions),
    ) as pool:
        for _ in range(min(2 * args.workers, len(items))):
            item = next(item_iter, None)
            if item is not None:
                pending.append((item[0], pool.submit(_process_log, item)))
        while pending:
            name, future = pending.popleft()
            result = future.result()
            if result["log"] != name:
                raise RuntimeError("nuPlan worker returned a mismatched log identity")
            results.append(result)
            print(json.dumps({"log_complete": name, "windows": result["windows"]}), flush=True)
            item = next(item_iter, None)
            if item is not None:
                pending.append((item[0], pool.submit(_process_log, item)))
    if len(results) != len(logs):
        raise ValueError(f"Completed {len(results)} of {len(logs)} source logs")

    total_windows = 0
    zero_window_logs = []
    with (output / "logs.jsonl").open("x") as logs_file:
        for result in results:
            with Path(result["manifest"]).open() as manifest_file:
                observed = sum(1 for _ in manifest_file)
            if observed != result["windows"]:
                raise ValueError(f"Per-log manifest count mismatch for {result['log']}")
            total_windows += observed
            if observed == 0:
                zero_window_logs.append(result["log"])
            logs_file.write(json.dumps({"log": result["log"], "windows": observed}) + "\n")

    if total_windows == 0:
        raise ValueError("No eligible nuPlan windows were produced; training manifest was not published")

    manifest_path = output / "diffusion_planner_training.json"
    temporary_manifest = output / "diffusion_planner_training.json.tmp"
    with temporary_manifest.open("x") as target:
        target.write("[\n")
        first = True
        manifest_windows = 0
        for result in results:
            with Path(result["manifest"]).open() as source_manifest:
                for line in source_manifest:
                    value = json.loads(line)
                    target.write(("" if first else ",\n") + json.dumps(value))
                    first = False
                    manifest_windows += 1
        target.write("\n]\n")
    if manifest_windows != total_windows:
        raise ValueError(f"Final manifest count mismatch: expected {total_windows}, wrote {manifest_windows}")
    temporary_manifest.replace(manifest_path)
    summary = {
        "status": "complete",
        "source_log_count": len(results),
        "window_count": total_windows,
        "zero_eligible_log_count": len(zero_window_logs),
        "zero_eligible_logs": zero_window_logs,
        "data_root": str(data_root),
        "training_manifest": str(manifest_path),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
