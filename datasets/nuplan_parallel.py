"""Bounded HDP feature extraction with writes in the original scenario order."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import shutil

from tqdm import tqdm


_processor = None


def reuse_completed(source, destination):
    import numpy as np

    source, destination = Path(source), Path(destination)
    if not source.is_dir() or source.resolve() == destination.resolve():
        raise ValueError("Resume source must be a separate existing directory")
    if any(destination.iterdir()):
        raise ValueError("Resume destination must be empty")
    names = [path.name for path in source.iterdir() if path.suffix == ".npz"]
    if not names:
        raise ValueError("Resume source contains no NPZ files")
    required = {"map_name", "token", "ego_current_state", "ego_agent_future",
                "neighbor_agents_past", "neighbor_agents_future", "static_objects",
                "lanes", "lanes_speed_limit", "lanes_has_speed_limit", "route_lanes",
                "route_lanes_speed_limit", "route_lanes_has_speed_limit"}
    for name in names:
        with np.load(source / name, allow_pickle=False) as data:
            if set(data.files) != required:
                raise ValueError(f"Unexpected NPZ fields: {source / name}")
            for key in data.files:
                data[key]  # Read every array so truncated/corrupt archives fail here.
            if name != f"{data['map_name'].item()}_{data['token'].item()}.npz":
                raise ValueError(f"NPZ identity differs from filename: {source / name}")
        with (source / name).open("rb") as src, (destination / name).open("xb") as dst:
            shutil.copyfileobj(src, dst)
    return set(names)


def _initialize(config):
    from hdp_nuplan.data_process.data_processor import DataProcessor

    global _processor
    _processor = DataProcessor(config)


def _process_scenario(scenario):
    return _processor.process_scenario(scenario)


def parallel_work(processor, scenarios, config, workers, completed=()):
    if workers < 1:
        raise ValueError("preprocess_workers must be positive")
    pending = deque()
    # Spawn reconstructs scenarios in workers instead of copying the full parent list.
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=_initialize, initargs=(config,)) as pool:
        with tqdm(total=len(scenarios)) as progress:
            for scenario in scenarios:
                if completed and f"{scenario._map_name}_{scenario.token}.npz" in completed:
                    progress.update(1)
                    continue
                pending.append(pool.submit(_process_scenario, scenario))
                if len(pending) >= 2 * workers:
                    processor.save_to_disk(processor._save_dir, pending.popleft().result())
                    progress.update(1)
            for result in pending:
                processor.save_to_disk(processor._save_dir, result.result())
                progress.update(1)
