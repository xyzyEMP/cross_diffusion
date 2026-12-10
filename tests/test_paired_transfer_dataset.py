import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from datasets.paired_transfer_dataset import (
    INPUT_KEYS,
    SUPPORT_HORIZONS,
    PairedTransferDataset,
)


def make_cache(extra_dog=False):
    sample_ids = list(SUPPORT_HORIZONS)
    sample_ids.extend(f"car_{i:03d}" for i in range(86))
    if extra_dog:
        sample_ids.append("dog_000999")
    count = len(sample_ids)
    mask = torch.zeros(count, 80, dtype=torch.bool)
    for index, sample_id in enumerate(sample_ids):
        horizon = SUPPORT_HORIZONS.get(sample_id, 80)
        mask[index, :horizon] = True
    return {
        "sample_ids": sample_ids,
        "inputs": {
            key: torch.zeros(count, 2,
                             dtype=torch.bool if key.endswith("has_speed_limit") else torch.float32)
            for key in INPUT_KEYS
        },
        "trajectory": torch.zeros(count, 80, 4),
        "valid_mask": mask,
        "task_frame_yaw": torch.zeros(count),
    }


def make_pairs():
    pairs = []
    car_index = 0
    for dog_id, count in (
        ("dog_000431", 45), ("dog_000433", 20), ("dog_000446", 10),
        ("dog_000466", 9), ("dog_000467", 2),
    ):
        for _ in range(count):
            pairs.append({
                "record_id": f"pair_{car_index:03d}",
                "dog_sample_id": dog_id,
                "car_sample_id": f"car_{car_index:03d}",
                "group": "train",
                "consistency_eligible": True,
                "factor_mask": [True, True, False],
                "comparison_horizons": [SUPPORT_HORIZONS[dog_id], 80],
            })
            car_index += 1
    pairs.extend({
        "record_id": f"candidate_{i:03d}",
        "consistency_eligible": False,
    } for i in range(40))
    return pairs


class PairedTransferDatasetTests(unittest.TestCase):
    def _write(self, directory, cache=None, pairs=None):
        cache_path = Path(directory) / "cache.pt"
        pairs_path = Path(directory) / "pairs.jsonl"
        torch.save(make_cache() if cache is None else cache, cache_path)
        rows = make_pairs() if pairs is None else pairs
        pairs_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return cache_path, pairs_path

    def _load(self, directory, cache=None, pairs=None):
        cache_path, pairs_path = self._write(directory, cache, pairs)
        return PairedTransferDataset(cache_path, pairs_path, SimpleNamespace(future_len=80))

    def test_fixed_support_pairs_samples_and_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = self._load(directory)
            self.assertEqual(dataset.support_ids, tuple(SUPPORT_HORIZONS))
            self.assertEqual(len(dataset.pairs), 86)
            self.assertEqual([len(dataset.pairs_by_target[key]) for key in dataset.support_ids],
                             [45, 20, 10, 9, 2])
            inputs, trajectory, mask = dataset.get_sample("dog_000431")
            self.assertEqual(set(inputs), INPUT_KEYS)
            self.assertEqual(tuple(trajectory.shape), (80, 4))
            self.assertEqual(int(mask.sum()), 61)
            self.assertEqual(float(dataset.frame_yaw("dog_000431")), 0.0)

            selected = dataset.sample_epoch(random.Random(47))
            repeated = dataset.sample_epoch(random.Random(47))
            self.assertEqual([p["record_id"] for p in selected],
                             [p["record_id"] for p in repeated])
            self.assertEqual({p["dog_sample_id"] for p in selected}, set(dataset.support_ids))
            self.assertTrue(all(p in dataset.pairs_by_target[p["dog_sample_id"]] for p in selected))

    def test_rejects_extra_dog_and_nonfinite_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "non-support dog"):
                self._load(directory, cache=make_cache(extra_dog=True))
        with tempfile.TemporaryDirectory() as directory:
            cache = make_cache()
            cache["inputs"]["lanes"][0, 0] = float("nan")
            with self.assertRaisesRegex(ValueError, "non-finite"):
                self._load(directory, cache=cache)

    def test_rejects_invalid_target_mask_and_review_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = make_cache()
            cache["valid_mask"][0, 60] = False
            with self.assertRaisesRegex(ValueError, "exactly 61"):
                self._load(directory, cache=cache)
        with tempfile.TemporaryDirectory() as directory:
            pairs = make_pairs()
            pairs[0]["factor_mask"] = [True, False, False]
            with self.assertRaisesRegex(ValueError, "factor_mask"):
                self._load(directory, pairs=pairs)

    def test_rejects_duplicate_pair_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            pairs = make_pairs()
            pairs[1]["record_id"] = pairs[0]["record_id"]
            with self.assertRaisesRegex(ValueError, "Duplicate pair record_id"):
                self._load(directory, pairs=pairs)


if __name__ == "__main__":
    unittest.main()
