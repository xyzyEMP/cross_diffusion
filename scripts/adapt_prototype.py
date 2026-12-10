"""Re-invert the reviewed pairs with the selected joint-trained centers and publish their memory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

from datasets.paired_transfer_dataset import PairedTransferDataset
from engine.prototype_inversion import invert_pair
from engine.training_utils import publish
from models.diffusion.prototype_flow import PrototypeFlowPlanner
from scripts.train_transfer import (
    add_inversion_arguments, inversion_options, load_pretrained, record_source_snapshot, reviewed_prefix, sample_batch,
)
from utils.config import Config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--args", required=True, help="Prototype model_args.json")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--output", required=True)
    add_inversion_arguments(parser)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--code-commit", help="Source checkout commit when deploying without Git metadata")
    args = parser.parse_args()
    model_args = json.loads(Path(args.args).read_text())
    config = Config(args.args, None)
    if config.planner != "prototype_flow":
        parser.error("--args must describe a trained prototype_flow planner")
    device = torch.device(args.device)
    config.device = str(device)
    model = PrototypeFlowPlanner(config)
    checkpoint = load_pretrained(model, args.checkpoint, "model", model_args)
    center_updates = checkpoint.get("prototype_center_updates")
    if (type(center_updates) is not int or center_updates < 1
            or checkpoint.get("method") not in ("joint", "fft") or "support_memory" in checkpoint):
        parser.error("Building 5-shot memory requires a checkpoint with jointly trained prototype centers")
    del checkpoint
    model.to(device).eval().requires_grad_(False)
    dataset = PairedTransferDataset(args.cache, args.pairs, config)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    commit = record_source_snapshot(output, args.code_commit)
    records, items = [], []
    inversion = inversion_options(args)
    for pair in dataset.pairs:
        dog_id, car_id = pair["dog_sample_id"], pair["car_sample_id"]
        dog_h, car_h = pair["comparison_horizons"]
        car = reviewed_prefix(sample_batch(dataset, car_id, config, device), car_h)
        dog = reviewed_prefix(sample_batch(dataset, dog_id, config, device), dog_h)
        fitted = invert_pair(model, car, dog, generator=rng, **inversion)
        items.append({key: fitted[key] for key in ("scene_features", "prototype_weights", "latent_offsets")})
        items[-1]["row_weights"] = torch.tensor(1. / len(dataset.pairs_by_target[dog_id]))
        records.append({"record_id": pair["record_id"], "dog_sample_id": dog_id, "car_sample_id": car_id,
                        "comparison_horizons": [dog_h, car_h], "epsilon": fitted["epsilon"],
                        "diagnostics": fitted["diagnostics"]})
    memory = {key: torch.stack([item[key] for item in items]) for key in items[0]}
    publish(records, output / "inversion.pt")
    publish({"model": model.state_dict(), "model_args": model_args, "support_memory": memory,
             "prototype_center_updates": center_updates, "center_checkpoint": args.checkpoint,
             "pair_ids": [r["record_id"] for r in records]}, output / "adapted.pt")
    publish({**vars(args), "commit": commit, "command": [sys.executable, *sys.argv], "python": sys.version,
             "torch": torch.__version__, "weights": "model", "precision": "fp32",
             "support_ids": list(dataset.support_ids), "pairs_inverted": len(items),
             "prototype_center_updates": center_updates, "network_updates_during_reinversion": 0},
            output / "run.json", is_json=True)


if __name__ == "__main__":
    main()
