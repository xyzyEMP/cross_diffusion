import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datasets import nuplan_split


class NuPlanSplitTests(unittest.TestCase):
    def test_writes_exact_train_subset_in_canonical_source_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split_run = root / "split_run"
            split_run.mkdir()
            pack_root = root / "pack"
            pack_root.mkdir()
            destination = root / "consumer_run" / "manifest.json"
            destination.parent.mkdir()

            names = ["map_c.npz", "map_a.npz", "map_b.npz"]
            source_list = root / "training.json"
            source_list.write_text(json.dumps(["map_a.npz", "map_b.npz", "map_c.npz"]))
            logs = {"log-a": "train", "log-b": "val"}
            (split_run / "logs.json").write_text(json.dumps(logs))
            mapping_db = split_run / "mapping.sqlite"
            with sqlite3.connect(mapping_db) as con:
                con.execute(
                    "CREATE TABLE samples(name TEXT PRIMARY KEY, token TEXT UNIQUE NOT NULL, log TEXT, split TEXT)"
                )
                con.executemany("INSERT INTO samples VALUES(?,?,?,?)", [
                    ("map_a.npz", "token-a", "log-a", "train"),
                    ("map_b.npz", "token-b", "log-b", "val"),
                    ("map_c.npz", "token-c", "log-a", "train"),
                ])
            (split_run / "split_plan.json").write_text(json.dumps({
                "status": "complete", "seed": 11,
                "mapping": {
                    "target_samples": 3, "matched_samples": 3, "missing": 0,
                    "duplicates": 0, "log_disjoint": True,
                },
                "splits": {
                    "train": {"samples": 2, "logs": 1},
                    "test": {"samples": 0, "logs": 0},
                    "val": {"samples": 1, "logs": 1},
                },
                "mapping_db": str(mapping_db),
                "source_npz_list": str(source_list),
                "git_commit": "commit",
            }))
            (pack_root / "shard.pack").write_bytes(b"abc")
            (pack_root / "shard.index.json").write_text(json.dumps({
                "format_version": 1, "shard_id": 0, "pack_size": 3,
                "sample_count": 3,
                "entries": [
                    {"name": name, "offset": index, "length": 1}
                    for index, name in enumerate(names)
                ],
            }))
            pack_manifest = pack_root / "manifest.json"
            pack_manifest.write_text(json.dumps({
                "format_version": 1, "sample_count": 3, "source_list_count": 3,
                "source_list": str(source_list),
                "shards": [{
                    "shard_id": 0, "pack": "shard.pack", "index": "shard.index.json",
                    "sample_count": 3, "pack_size": 3,
                }],
            }))

            with patch.object(nuplan_split, "_SAMPLE_COUNT", 3):
                provenance = nuplan_split.wait_for_train_manifest(
                    split_run, destination, pack_manifest,
                )

            manifest_path = Path(provenance["manifest_path"])
            self.assertEqual(json.loads(manifest_path.read_text()), ["map_a.npz", "map_c.npz"])
            self.assertEqual(provenance["train_size"], 2)
            self.assertEqual(provenance["seed"], 11)
            self.assertEqual(provenance["sample_order"], "canonical source list order")


if __name__ == "__main__":
    unittest.main()
