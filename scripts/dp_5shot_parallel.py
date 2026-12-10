"""Parallel navigation evaluation for DP five-shot training and testing."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import json
import multiprocessing
import os
import sys


def rollout_rows(model, config, navigation, tasks, seeds):
    from scripts.evaluate_transfer import native_rollout

    rows = []
    for seed in seeds:
        for index, record in tasks:
            row = native_rollout(record, config, model, navigation, index, seed)
            rows.append(dict(row, inference_seed=seed))
    return rows


def worker(gpu, args_path, map_root, state, tasks, seeds, sampling_mode):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    import torch
    from evaluation.native_navigation import NavigationMap
    from models.diffusion.planner import Diffusion_Planner
    from utils.config import Config

    config = Config(args_path, None)
    config.device = "cuda"
    config.dp_sampling_mode = sampling_mode
    model = Diffusion_Planner(config)
    model.load_state_dict(torch.load(io.BytesIO(state), map_location="cpu"), strict=True)
    return rollout_rows(model.cuda().eval(), config, NavigationMap(map_root), tasks, seeds)


def _finalize_rows(rows, records, seeds, require_complete):
    from scripts.evaluate_transfer import aggregate

    by_id = {(row["inference_seed"], row["sample_id"]): row for row in rows}
    if len(by_id) != len(rows) or len(rows) != len(records) * len(seeds):
        raise ValueError("Incorrect parallel navigation coverage")
    rows = [by_id[seed, record["sample_id"]] for seed in seeds for record in records]
    valid = [row for row in rows if row["included_in_denominator"]]
    if require_complete and len(valid) != len(rows):
        raise ValueError("Input failure in validation")
    return rows, aggregate(valid) if valid else None


def evaluator(devices, args_path, map_root):
    import torch

    def evaluate(model, config, records, navigation, seeds, require_complete=True):
        tasks = list(enumerate(records))
        shards = [tasks[i::len(devices)] for i in range(len(devices))]
        weights = io.BytesIO()
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, weights)
        was_training = model.training
        try:
            with ProcessPoolExecutor(len(devices) - 1, mp_context=multiprocessing.get_context("spawn")) as pool:
                jobs = [pool.submit(worker, gpu, args_path, map_root, weights.getvalue(), shard, seeds,
                                    getattr(config, "dp_sampling_mode", "legacy"))
                        for gpu, shard in zip(devices[1:], shards[1:])]
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    rows = rollout_rows(model.eval(), config, navigation, shards[0], seeds)
                for job in jobs:
                    rows.extend(job.result())
        finally:
            model.train(was_training)
        return _finalize_rows(rows, records, seeds, require_complete)

    return evaluate


def distributed_evaluate(model, config, records, navigation, seeds, require_complete=True):
    import torch
    import torch.distributed as dist

    world_size = dist.get_world_size()
    rank = dist.get_rank()
    tasks = list(enumerate(records))
    was_training = model.training
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            local_rows = rollout_rows(model.eval(), config, navigation, tasks[rank::world_size], seeds)
        gathered = [None] * world_size
        dist.all_gather_object(gathered, local_rows)
    finally:
        model.train(was_training)
    return _finalize_rows([row for shard in gathered for row in shard], records, seeds, require_complete)


def main():
    from scripts import evaluate_transfer, train_transfer

    mode = sys.argv.pop(1)
    parser = argparse.ArgumentParser(add_help=False)
    for name in ("args", "map-root", "scenario-root", "checkpoint", "checkpoint-weights",
                 "val-navigation-manifest", "cache", "pairs"):
        parser.add_argument("--" + name)
    args, _ = parser.parse_known_args()
    if mode == "check":
        from datasets.paired_transfer_dataset import PairedTransferDataset
        from evaluation.native_navigation import NavigationMap
        from models.diffusion.planner import Diffusion_Planner
        from utils.config import Config

        config = Config(args.args, None)
        config.device = "cuda"
        dataset = PairedTransferDataset(args.cache, args.pairs, config)
        assert len(dataset.support_ids) == 5 and len(dataset.pairs) == 86
        model = Diffusion_Planner(config)
        train_transfer.load_pretrained(model, args.checkpoint, args.checkpoint_weights,
                                       json.loads(open(args.args).read()))
        model.cuda()
        tasks = evaluate_transfer.load_native_tasks(args.val_navigation_manifest, args.scenario_root, "val")[:4]
        nav = NavigationMap(args.map_root)
        evaluate_transfer.validate_native_map(nav)
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        serial = evaluate_transfer.evaluate_native(model, config, tasks, nav, [11])
        parallel = evaluator([gpu, gpu], args.args, args.map_root)(model, config, tasks, nav, [11])
        for result in (serial, parallel):
            for row in result[0]:
                row.pop("mean_inference_s")
        if serial != parallel:
            raise ValueError("Serial and sharded smoke results differ")
        print("PASS: 5 supports, 86 pairs, 4 real rollouts identical except inference timing")
        return
    if mode == "train" and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        evaluate_transfer.evaluate_native = distributed_evaluate
    else:
        devices = os.environ["DP_EVAL_GPUS"].split(",")
        evaluate_transfer.evaluate_native = evaluator(devices, args.args, args.map_root)
    {"train": train_transfer.main, "test": evaluate_transfer.main}[mode]()


if __name__ == "__main__":
    main()
