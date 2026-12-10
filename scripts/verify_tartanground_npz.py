"""Verify each ANYmal candidate and reconstruct every valid DP future from raw poses."""

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from datasets.nuplan_prototype import NuPlanPrototypeDataset


def index_rows(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    by_id = {row["sample_id"]: row for row in rows}
    if len(rows) != len(by_id):
        raise ValueError(f"Duplicate sample IDs in {path}")
    return by_id


def wrapped(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def verify_window(row, data_root, dataset, index, xy, yaw, end):
    step = row["current_step"]
    count = min(80, end - step)
    filename = f"ModularNeighborhood_{row['sample_id']}.npz"
    if row["file"] != filename or row["valid_frames"] != count:
        raise ValueError(f"{filename}: incorrect filename or valid length")
    _, target, mask, identity = dataset[index]
    if identity != filename:
        raise ValueError(f"{filename}: dataset returned a different identity")
    expected_mask = np.arange(80) < count
    np.testing.assert_array_equal(mask.numpy(), expected_mask)
    np.testing.assert_array_equal(target.numpy()[~expected_mask], 0)
    np.testing.assert_allclose(row["origin_xy_nwu"], xy[step], atol=1e-6, rtol=0)
    np.testing.assert_allclose(wrapped(row["origin_heading_nwu"] - yaw[step]), 0, atol=1e-6)
    with np.load(data_root / filename, allow_pickle=False) as data:
        future = data["ego_agent_future"]
        if future.shape != (80, 3) or future.dtype != np.float32:
            raise ValueError(f"{filename}: expected float32 future [80,3]")
        np.testing.assert_array_equal(data["ego_future_valid_mask"], expected_mask)
        np.testing.assert_array_equal(future[~expected_mask], 0)
        neighbors = data["neighbor_agents_future"]
        if neighbors.shape != (dataset.config.agent_num, 80, 3) or np.any(neighbors):
            raise ValueError(f"{filename}: invalid empty neighbor slots")

    c, s = np.cos(yaw[step]), np.sin(yaw[step])
    world_xy = future[:count, :2] @ np.array([[c, s], [-s, c]]) + xy[step]
    world_yaw = future[:count, 2].astype(np.float64) + yaw[step]
    frames = slice(step + 1, step + count + 1)
    xy_error = np.linalg.norm(world_xy - xy[frames], axis=1).max()
    yaw_error = np.abs(wrapped(world_yaw - yaw[frames])).max()
    if xy_error > 2e-4 or yaw_error > 2e-6:
        raise ValueError(f"{filename}: world reconstruction error {xy_error} m, {yaw_error} rad")
    np.testing.assert_array_equal(target[:count, :2].numpy(), future[:count, :2])
    decoded_yaw = np.arctan2(target[:count, 3].numpy(), target[:count, 2].numpy())
    np.testing.assert_allclose(wrapped(decoded_yaw - future[:count, 2]), 0, atol=1e-6)
    return float(xy_error), float(yaw_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-root", "output", "args"):
        parser.add_argument("--" + name, type=Path, required=True)
    options = parser.parse_args()
    output = options.output
    coverage = index_rows(output / "coverage.jsonl")
    summary = json.loads((output / "summary.json").read_text())
    old = index_rows(Path(summary["inputs"]["legacy_run"]) / "tasks.jsonl")
    manifest = json.loads((output / "manifest.json").read_text())
    files = {name: i for i, name in enumerate(manifest)}
    expected_files = {r["file"] for r in coverage.values() if r["status"] == "ok"}
    if (len(files) != len(manifest) or set(files) != expected_files
            or {p.name for p in (output / "data").iterdir()} != expected_files):
        raise ValueError("The successful windows, manifest and output files differ")
    for name, status in (("tails.jsonl", "tail"), ("route_failures.jsonl", "route_failure")):
        if index_rows(output / name) != {k: v for k, v in coverage.items() if v["status"] == status}:
            raise ValueError(f"{name}: exception list differs from candidate coverage")
    config = SimpleNamespace(**json.loads(options.args.read_text()))
    dataset = NuPlanPrototypeDataset(output / "data", output / "manifest.json", config)
    seen = set()
    frames = 0
    max_xy = max_yaw = 0.
    lengths = Counter()
    dirs = sorted(p for p in (options.raw_root / "Data_anymal").iterdir() if p.is_dir())
    if [p.name for p in dirs] != [f"P{i}" for i in range(2000, 2024)]:
        raise ValueError("Expected ANYmal P2000 to P2023")
    for path in dirs:
        raw = np.loadtxt(path / "pose_lcam_front.txt")
        metadata = json.loads((path / f"{path.name}_metadata.json").read_text())
        if raw.shape != (metadata["num_poses"], 7) or not np.isfinite(raw).all():
            raise ValueError(f"{path.name}: bad raw poses")
        frames += len(raw)
        xy = raw[:, :2] * [1., -1.]
        # NWU reflects east and down; heading is the observed camera's local x axis.
        axes = Rotation.from_quat(raw[:, 3:]).as_matrix()[:, :, 0]
        yaw = np.arctan2(-axes[:, 1], axes[:, 0])
        for step in range(20, len(raw), 10):
            sample = f"anymal_{path.name}_{step:06d}"
            row = coverage[sample]
            seen.add(sample)
            if row["current_step"] != step or row["trajectory_id"] != path.name:
                raise ValueError(f"{sample}: candidate identity differs")
            distances = np.linalg.norm(np.diff(xy[step:], axis=0), axis=1).cumsum()
            first = int(np.searchsorted(distances, 8.))
            if first == len(distances):
                if row["status"] != "tail" or row["reason"] != "remaining_source_arc_below_8m":
                    raise ValueError(f"{sample}: incorrect tail classification")
                continue
            end = step + first + 1
            if row["end_source_frame"] != end:
                raise ValueError(f"{sample}: incorrect first 8 m crossing")
            np.testing.assert_allclose(row["goal_xy_nwu"], xy[end], atol=1e-6, rtol=0)
            if sample in old and row["status"] != old[sample]["status"]:
                raise ValueError(f"{sample}: archived route outcome differs")
            if row["status"] == "route_failure":
                if not row["reason"] or (sample in old and row["reason"] != old[sample]["reason"]):
                    raise ValueError(f"{sample}: route failure reason differs")
            elif row["status"] == "ok":
                err_xy, err_yaw = verify_window(row, output / "data", dataset, files[row["file"]], xy, yaw, end)
                max_xy, max_yaw = max(max_xy, err_xy), max(max_yaw, err_yaw)
                lengths[min(80, end-step)] += 1
            else:
                raise ValueError(f"{sample}: unexpected outcome {row['status']}")
    if seen != set(coverage) or old.keys() - seen or sum(lengths.values()) != len(dataset):
        raise ValueError("Raw candidates, coverage and loaded samples do not reconcile")
    report = dict(status="passed", trajectories=len(dirs), raw_frames=frames, candidates=len(seen),
                  counts=dict(Counter(r["status"] for r in coverage.values())), loaded=len(dataset),
                  valid_frames=sum(n * total for n, total in lengths.items()), full_windows=lengths[80],
                  short_windows=len(dataset)-lengths[80], max_world_xy_error_m=max_xy,
                  max_world_yaw_error_rad=max_yaw)
    with (output / "verification.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
