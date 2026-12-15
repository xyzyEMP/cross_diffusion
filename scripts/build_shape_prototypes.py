"""Build an unsupervised nuPlan trajectory-shape dictionary with full Lloyd K-means."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import json
import math
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np

from datasets.nuplan_packed_source import PackedNuPlanSource
from datasets.transforms.nuplan_future import read_future
from datasets.transforms.trajectory_shape import SHAPE_FORMAT, canonicalize_trajectory


SHAPE_NORMALIZATION = (
    "prepend local origin; keep up to 80 valid future frames through the first frame reaching 8 m "
    "of arc length; zero shape for prefix length <= 0.1 m; otherwise resample XY uniformly by "
    "arc length and divide by prefix length; no rotation"
)


def _progress(status, **fields):
    print(json.dumps({"status": status, **fields}), flush=True)


def _manifest_entries(root, manifest, *, packed=False):
    started = time.monotonic()
    if manifest is None:
        _progress("discovering_source", root=str(root), completed=0)
        entries = []
        last_report = started
        for path in root.rglob("*.npz"):
            if path.is_file():
                entries.append(path.relative_to(root).as_posix())
                now = time.monotonic()
                if len(entries) == 1 or len(entries) % 10000 == 0 or now - last_report >= 30:
                    _progress("discovering_source", root=str(root), completed=len(entries))
                    last_report = now
        _progress("sorting_source", count=len(entries))
        entries.sort()
    else:
        _progress("reading_manifest", manifest=str(manifest))
        entries = json.loads(Path(manifest).read_text(encoding="utf-8"))
        if not isinstance(entries, list) or not entries:
            raise ValueError("manifest must be a nonempty JSON list of relative NPZ paths")
        if not all(isinstance(item, str) and item for item in entries):
            raise ValueError("manifest entries must be nonempty strings")
        for item in entries:
            path = Path(item)
            if ("\\" in item or path.is_absolute() or ".." in path.parts or path.suffix != ".npz"):
                raise ValueError(f"unsafe manifest path: {item!r}")
        if len(set(entries)) != len(entries):
            raise ValueError("manifest contains duplicate paths")
    basenames = [Path(item).name for item in entries]
    if len(set(basenames)) != len(basenames):
        raise ValueError("manifest contains duplicate NPZ basenames")
    if not entries:
        raise ValueError("no NPZ files found in source")
    if packed:
        return entries
    _progress("validating_source_paths", count=len(entries), completed=0)
    last_report = time.monotonic()
    for index, item in enumerate(entries):
        path = (root / item).resolve(strict=True)
        if not path.is_file() or not path.is_relative_to(root):
            raise ValueError(f"source path is not a file under --npz-dir: {item}")
        now = time.monotonic()
        completed = index + 1
        if completed == 1 or completed % 10000 == 0 or now - last_report >= 30:
            _progress("validating_source_paths", count=len(entries), completed=completed)
            last_report = now
    _progress("manifest_ready", count=len(entries), elapsed_seconds=time.monotonic() - started)
    return entries


def _load_shape(npz_path, num_points, sample_name):
    with np.load(npz_path, allow_pickle=False) as data:
        future, mask = read_future(data, sample_name)
    return canonicalize_trajectory(future[:, :2], mask, num_points)


def _iter_shapes(root, entries, num_points, workers, packed_source=None):
    sources = ((root / entry for entry in entries) if packed_source is None else
               (BytesIO(packed_source.read(index)) for index in range(len(entries))))
    if workers == 1:
        for entry, source in zip(entries, sources):
            yield _load_shape(source, num_points, entry)
        return
    pending = deque()
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for entry, source in zip(entries, sources):
            pending.append(pool.submit(_load_shape, source, num_points, entry))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        for future in pending:
            yield future.result()


def _torch_distances(torch, batch, centers):
    return ((batch[:, None, :] - centers[None, :, :]) ** 2).sum(dim=2)


def _initialize_kmeanspp(torch, shapes, count, rng, device, chunk_size):
    sample_count, dimension = shapes.shape
    first = int(rng.integers(sample_count))
    centers = [torch.as_tensor(np.array(shapes[first]), dtype=torch.float32, device=device)]
    closest = np.empty(sample_count, dtype=np.float64)
    center = centers[0]
    for start in range(0, sample_count, chunk_size):
        stop = min(start + chunk_size, sample_count)
        batch = torch.as_tensor(np.array(shapes[start:stop]), dtype=torch.float32, device=device)
        closest[start:stop] = _torch_distances(torch, batch, center[None, :])[:, 0].cpu().numpy()
    for _ in range(1, count):
        total = float(closest.sum(dtype=np.float64))
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError(f"fewer than {count} distinct shape vectors in source")
        threshold = rng.random() * total
        index = int(np.searchsorted(np.cumsum(closest, dtype=np.float64), threshold, side="right"))
        index = min(index, sample_count - 1)
        centers.append(torch.as_tensor(np.array(shapes[index]), dtype=torch.float32, device=device))
        center = centers[-1]
        for start in range(0, sample_count, chunk_size):
            stop = min(start + chunk_size, sample_count)
            batch = torch.as_tensor(np.array(shapes[start:stop]), dtype=torch.float32, device=device)
            distance = _torch_distances(torch, batch, center[None, :])[:, 0].cpu().numpy()
            closest[start:stop] = np.minimum(closest[start:stop], distance)
    return torch.stack(centers)


def _lloyd(torch, shapes, count, rng, device, max_iterations, tolerance, chunk_size):
    sample_count, dimension = shapes.shape
    centers = _initialize_kmeanspp(torch, shapes, count, rng, device, chunk_size)
    converged = False
    reason = "max_iterations"
    iterations = 0
    for iteration in range(1, max_iterations + 1):
        sums = torch.zeros((count, dimension), dtype=torch.float64, device=device)
        counts = torch.zeros(count, dtype=torch.int64, device=device)
        for start in range(0, sample_count, chunk_size):
            stop = min(start + chunk_size, sample_count)
            batch = torch.as_tensor(np.array(shapes[start:stop]), dtype=torch.float32, device=device)
            distances = _torch_distances(torch, batch, centers)
            labels = distances.argmin(dim=1)
            sums.index_add_(0, labels, batch.to(torch.float64))
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.int64))
        if (counts == 0).any():
            empty = torch.nonzero(counts == 0).flatten().cpu().tolist()
            raise ValueError(f"Lloyd iteration {iteration} produced empty clusters: {empty}")
        updated = (sums / counts[:, None]).to(torch.float32)
        shift = torch.linalg.vector_norm(updated - centers, dim=1).max().item()
        centers = updated
        iterations = iteration
        print(json.dumps({"status": "clustering", "iteration": iteration,
                          "maximum_center_shift": shift}), flush=True)
        if shift <= tolerance:
            converged = True
            reason = "center_shift_tolerance"
            break

    final_counts = torch.zeros(count, dtype=torch.int64, device=device)
    inertia = 0.0
    for start in range(0, sample_count, chunk_size):
        stop = min(start + chunk_size, sample_count)
        batch = torch.as_tensor(np.array(shapes[start:stop]), dtype=torch.float32, device=device)
        distances = _torch_distances(torch, batch, centers)
        nearest, labels = distances.min(dim=1)
        inertia += float(nearest.sum().item())
        final_counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.int64))
    if (final_counts == 0).any():
        empty = torch.nonzero(final_counts == 0).flatten().cpu().tolist()
        raise ValueError(f"final assignment produced empty clusters: {empty}")
    return centers.cpu().numpy().astype(np.float32), {
        "iterations": iterations,
        "converged": converged,
        "termination_reason": reason,
        "inertia": inertia,
        "cluster_counts": final_counts.cpu().tolist(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-dir", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--nuplan-pack-manifest", help="NPZ shard manifest in --npz-dir")
    parser.add_argument("--output", required=True)
    parser.add_argument("--prototype-count", type=int, default=32)
    parser.add_argument("--num-points", type=int, default=80)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of processes used to read NPZ trajectory shapes")
    args = parser.parse_args(argv)
    if args.prototype_count < 2 or args.num_points < 1 or args.max_iterations < 1 or args.chunk_size < 1:
        parser.error("prototype-count >= 2; num-points, max-iterations and chunk-size must be positive")
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("tolerance must be finite and nonnegative")
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.nuplan_pack_manifest is not None and args.manifest is None:
        parser.error("--nuplan-pack-manifest requires --manifest to select training samples")

    _progress("startup", npz_dir=args.npz_dir, manifest=args.manifest, output=args.output)
    import torch

    try:
        device = torch.device(args.device)
    except (RuntimeError, ValueError) as exc:
        parser.error(f"invalid --device: {exc}")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was explicitly requested but is unavailable")

    root = Path(args.npz_dir).resolve(strict=True)
    if not root.is_dir():
        parser.error("--npz-dir must be a directory")
    manifest_path = Path(args.manifest).resolve(strict=True) if args.manifest else None
    pack_manifest = (Path(args.nuplan_pack_manifest).resolve(strict=True)
                     if args.nuplan_pack_manifest is not None else None)
    entries = _manifest_entries(root, manifest_path, packed=pack_manifest is not None)
    packed_source = None
    if pack_manifest is not None:
        _progress("indexing_packs", manifest=str(pack_manifest), count=len(entries))
        packed_source = PackedNuPlanSource(root, pack_manifest, [entry.encode() for entry in entries])
        packed_source.keep_shards_open = True
    output = Path(args.output)
    _progress("creating_output", output=str(output))
    output.mkdir(parents=True, exist_ok=False)
    (output / "source_manifest.json").write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")

    shapes_path = output / "shapes.npy"
    shapes = np.lib.format.open_memmap(shapes_path, mode="w+", dtype=np.float32,
                                       shape=(len(entries), args.num_points, 2))
    _progress("reading_shapes", completed=0, total=len(entries), workers=args.workers)
    try:
        for index, shape in enumerate(_iter_shapes(root, entries, args.num_points, args.workers, packed_source)):
            shapes[index] = shape
            if index == 0 or (index + 1) % 10000 == 0:
                print(json.dumps({"status": "reading_shapes", "completed": index + 1,
                                  "total": len(entries)}), flush=True)
    finally:
        if packed_source is not None:
            packed_source.close()
    shapes.flush()

    centers, fit = _lloyd(torch, shapes.reshape(len(entries), -1), args.prototype_count,
                          np.random.default_rng(args.seed), device, args.max_iterations,
                          args.tolerance, args.chunk_size)
    if len(np.unique(centers, axis=0)) != args.prototype_count:
        raise ValueError("K-means produced exactly identical centers; refusing an unloadable dictionary")
    result = {
        "format": SHAPE_FORMAT,
        "centers": centers.reshape(args.prototype_count, args.num_points, 2).tolist(),
        "count": args.prototype_count,
        "num_points": args.num_points,
        "source_root": str(root),
        "source_manifest": str(output / "source_manifest.json"),
        "source_count": len(entries),
        "read_workers": args.workers,
        "seed": args.seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "max_iterations": args.max_iterations,
        "tolerance": args.tolerance,
        "chunk_size": args.chunk_size,
        "algorithm": "full_batch_lloyd_kmeans++",
        "normalization": SHAPE_NORMALIZATION,
        "status": "complete",
        **fit,
    }
    if pack_manifest is not None:
        result["source_pack_manifest"] = str(pack_manifest)
    (output / "prototypes.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in
                      ("status", "source_count", "count", "num_points", "iterations", "converged", "termination_reason")}))


if __name__ == "__main__":
    main()
