import json
import contextlib
import io
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.nuplan_prototype import NuPlanPrototypeDataset, full_source_batches
from datasets.transforms.nuplan_future import prepare_nuplan_future
from scripts.build_shape_prototypes import _load_shape


def _config():
    return SimpleNamespace(
        agent_num=2,
        time_len=3,
        agent_state_dim=11,
        static_objects_num=2,
        static_objects_state_dim=10,
        lane_num=3,
        lane_len=2,
        lane_state_dim=12,
        route_num=2,
        route_len=2,
        route_state_dim=12,
        future_len=80,
    )


def _write_npz(path, map_name="mini-map", token="window-001", future=None, future_mask=None, marker=0.):
    path.parent.mkdir(parents=True, exist_ok=True)
    if future is None:
        future = np.zeros((80, 3), dtype=np.float32)
        future[1] = [1., 2., math.pi / 2]
        future_mask = [True, True] + [False] * 78
    fields = dict(
        map_name=np.asarray(map_name),
        token=np.asarray(token),
        ego_current_state=np.full(10, marker, dtype=np.float32),
        ego_agent_future=np.asarray(future, dtype=np.float32),
        neighbor_agents_past=np.zeros((2, 3, 11), dtype=np.float32),
        neighbor_agents_future=np.zeros((2, len(future), 3), dtype=np.float32),
        static_objects=np.zeros((2, 10), dtype=np.float32),
        lanes=np.zeros((3, 2, 12), dtype=np.float32),
        lanes_speed_limit=np.zeros((3, 1), dtype=np.float32),
        lanes_has_speed_limit=np.zeros((3, 1), dtype=np.bool_),
        route_lanes=np.zeros((2, 2, 12), dtype=np.float32),
        route_lanes_speed_limit=np.zeros((2, 1), dtype=np.float32),
        route_lanes_has_speed_limit=np.zeros((2, 1), dtype=np.bool_),
    )
    if future_mask is not None:
        fields["ego_future_valid_mask"] = np.asarray(future_mask)
    np.savez(path, **fields)


def _write_pack(root, shards):
    root.mkdir(parents=True, exist_ok=True)
    manifest_shards = []
    for shard_id, entries in shards:
        pack_name, index_name = f"{shard_id}.pack", f"{shard_id}.json"
        offset, index_entries, chunks = 0, [], []
        for name, raw in entries:
            index_entries.append({"name": name, "offset": offset, "length": len(raw)})
            chunks.append(raw)
            offset += len(raw)
        (root / pack_name).write_bytes(b"".join(chunks))
        (root / index_name).write_text(json.dumps({
            "format_version": 1, "shard_id": shard_id, "pack_size": offset, "sample_count": len(entries),
            "entries": index_entries,
        }))
        manifest_shards.append({
            "shard_id": shard_id, "pack": pack_name, "index": index_name,
            "sample_count": len(entries), "pack_size": offset,
        })
    manifest = root / "pack_manifest.json"
    manifest.write_text(json.dumps({
        "format_version": 1, "sample_count": sum(x["sample_count"] for x in manifest_shards),
        "shards": manifest_shards,
    }))
    return manifest


class NuPlanPrototypeDatasetTests(unittest.TestCase):
    def _manifest(self, root, entries):
        path = root / "manifest.json"
        path.write_text(json.dumps(entries))
        return path

    def test_official_npz_identity_native_poses_and_valid_origin(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "npz"
            relative = "mini-map_window-001.npz"
            _write_npz(root / relative)
            manifest = self._manifest(Path(directory), [relative])

            config = _config()
            config.future_len = 12
            with self.assertRaisesRegex(ValueError, "future_len=80"):
                NuPlanPrototypeDataset(root, manifest, config)
            dataset = NuPlanPrototypeDataset(root, manifest, _config())
            inputs, target, valid_mask, identity = dataset[0]

            self.assertEqual(len(dataset), 1)
            self.assertEqual(identity, relative)
            self.assertEqual(tuple(inputs["ego_current_state"].shape), (10,))
            self.assertEqual(tuple(inputs["neighbor_agents_past"].shape), (2, 3, 11))
            self.assertEqual(tuple(target.shape), (80, 4))
            self.assertEqual(valid_mask.tolist(), [True, True] + [False] * 78)
            torch.testing.assert_close(target[0], torch.tensor([0., 0., 1., 0.]))
            torch.testing.assert_close(target[1], torch.tensor([1., 2., 0., 1.]), atol=1e-6, rtol=0.)

    def test_full_future_with_mask_preserves_valid_zero_pose_and_masks_padding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "npz"
            relative = "mini-map_window-001.npz"
            future = np.zeros((80, 3), dtype=np.float32)
            future[1] = [1., 2., math.pi / 2]
            _write_npz(root / relative, future=future, future_mask=[True, True] + [False] * 78)
            config = _config()
            dataset = NuPlanPrototypeDataset(root, self._manifest(Path(directory), [relative]), config)

            _, target, valid_mask, _ = dataset[0]

            self.assertEqual(valid_mask.tolist(), [True, True] + [False] * 78)
            torch.testing.assert_close(target[0], torch.tensor([0., 0., 1., 0.]))
            torch.testing.assert_close(target[1], torch.tensor([1., 2., 0., 1.]), atol=1e-6, rtol=0.)
            torch.testing.assert_close(target[2:], torch.zeros((78, 4)))

    def test_first_crossing_controls_loose_packed_and_dictionary_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            name = "mini-map_window-001.npz"
            path = root / name
            config = _config()
            manifest = self._manifest(root, [name])
            future = np.zeros((80, 3), dtype=np.float32)
            future[:3] = [[4., 0., 0.], [4., 5., math.pi / 2], [-8., 5., math.pi]]
            _write_npz(path, future=future)
            with np.load(path, allow_pickle=False) as data:
                raw = dict(data)
            raw["neighbor_agents_future"].fill(1.)
            for mask, message in ((None, "missing ego_future_valid_mask"),
                                  (np.ones(80, dtype=bool), "extends beyond")):
                _write_npz(path, future=future, future_mask=mask)
                with self.assertRaisesRegex(ValueError, message):
                    NuPlanPrototypeDataset(root, manifest, config)[0]
                with self.assertRaisesRegex(ValueError, message):
                    _load_shape(path, 80, name)

            window = prepare_nuplan_future(raw)
            np.testing.assert_array_equal(window["neighbor_agents_future"][:, :2], 1.)
            np.testing.assert_array_equal(window["neighbor_agents_future"][:, 2:], 0.)
            np.savez_compressed(path, **window)
            packed = root / "pack"
            index = _write_pack(packed, [(0, [(name, path.read_bytes())])])
            for dataset in (NuPlanPrototypeDataset(root, manifest, config),
                            NuPlanPrototypeDataset(packed, manifest, config, pack_manifest=index)):
                _, target, mask, _ = dataset[0]
                self.assertEqual(mask.tolist(), [True, True] + [False] * 78)
                torch.testing.assert_close(target[1], torch.tensor([4., 5., 0., 1.]), atol=1e-6, rtol=0.)
                torch.testing.assert_close(target[2:], torch.zeros(78, 4))
            np.testing.assert_allclose(_load_shape(path, 80, name)[-1], [4 / 9, 5 / 9])

    def test_slow_motion_keeps_native_gt_through_frame_80(self):
        future = np.zeros((81, 3), dtype=np.float32)
        future[79:, 0] = [0.013, 10.]
        data = prepare_nuplan_future(dict(ego_agent_future=future, neighbor_agents_future=future[None]))
        np.testing.assert_array_equal(data["ego_agent_future"], future[:80])
        np.testing.assert_array_equal(data["ego_future_valid_mask"], np.ones(80, dtype=bool))

    def test_rejects_invalid_explicit_future_masks_and_nonzero_padding(self):
        bad_masks = (
            (np.ones(80, dtype=np.uint8), "must be bool"),
            (np.isin(np.arange(80), [0, 2]), "contiguous true prefix"),
            (np.zeros(80, dtype=np.bool_), "nonempty contiguous true prefix"),
            (np.array([True, True, False], dtype=np.bool_), r"shape \(80,\)"),
        )
        for mask, message in bad_masks:
            with self.subTest(mask=mask):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory) / "npz"
                    relative = "mini-map_window-001.npz"
                    _write_npz(root / relative, future=np.zeros((80, 3), dtype=np.float32), future_mask=mask)
                    dataset = NuPlanPrototypeDataset(root, self._manifest(Path(directory), [relative]), _config())
                    with self.assertRaisesRegex(ValueError, message):
                        dataset[0]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "npz"
            relative = "mini-map_window-001.npz"
            _write_npz(root / relative, future=np.zeros((3, 3), dtype=np.float32),
                       future_mask=[True, True] + [False] * 78)
            dataset = NuPlanPrototypeDataset(root, self._manifest(Path(directory), [relative]), _config())
            with self.assertRaisesRegex(ValueError, "length must match"):
                dataset[0]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "npz"
            relative = "mini-map_window-001.npz"
            future = np.zeros((80, 3), dtype=np.float32)
            future[3, 0] = 1.
            _write_npz(root / relative, future=future, future_mask=[True, True] + [False] * 78)
            dataset = NuPlanPrototypeDataset(root, self._manifest(Path(directory), [relative]), _config())
            with self.assertRaisesRegex(ValueError, "must be zero padded"):
                dataset[0]

    def test_rejects_duplicate_manifest_identity_and_corrupt_npz(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "npz"
            relative = "mini-map_window-001.npz"
            _write_npz(root / relative)
            with self.assertRaisesRegex(ValueError, "Duplicate source window"):
                NuPlanPrototypeDataset(root, self._manifest(Path(directory), [relative, relative]), _config())

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "npz"
            relative = "mini-map_window-002.npz"
            _write_npz(root / relative)
            dataset = NuPlanPrototypeDataset(root, self._manifest(Path(directory), [relative]), _config())
            with self.assertRaises(ValueError):
                dataset[0]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "npz"
            relative = "mini-map_window-001.npz"
            root.mkdir()
            (root / relative).write_bytes(b"truncated npz")
            dataset = NuPlanPrototypeDataset(root, self._manifest(Path(directory), [relative]), _config())
            with self.assertRaises(ValueError):
                dataset[0]

    def test_packed_subset_preserves_manifest_order_and_matches_loose_npz(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            loose, packed = root / "loose", root / "packed"
            names = [f"mini-map_window-{index:03d}.npz" for index in range(4)]
            raws = []
            for index, name in enumerate(names[:3]):
                path = loose / name
                _write_npz(path, token=name.removesuffix(".npz").split("_")[-1], marker=index + 1.)
                raws.append(path.read_bytes())
            heldout = b"this heldout sample must never be loaded as NPZ"
            _write_pack(packed, [
                (0, [(names[2], raws[2]), (names[3], heldout)]),
                (1, [(names[0], raws[0]), (names[1], raws[1])]),
            ])
            train_manifest = root / "train.json"
            selected = [names[1], names[2], names[0]]
            train_manifest.write_text(json.dumps(selected))
            loose_manifest = root / "loose.json"
            loose_manifest.write_text(json.dumps(selected))
            loose_dataset = NuPlanPrototypeDataset(loose, loose_manifest, _config())
            packed_dataset = NuPlanPrototypeDataset(
                packed, train_manifest, _config(), pack_manifest=packed / "pack_manifest.json")

            self.assertEqual(len(packed_dataset), len(selected))
            for index, expected_name in enumerate(selected):
                loose_item, packed_item = loose_dataset[index], packed_dataset[index]
                self.assertEqual(packed_item[3], expected_name)
                self.assertEqual(loose_item[3], packed_item[3])
                self.assertEqual(loose_item[2].tolist(), packed_item[2].tolist())
                torch.testing.assert_close(loose_item[1], packed_item[1], rtol=0., atol=0.)
                for key in loose_item[0]:
                    torch.testing.assert_close(loose_item[0][key], packed_item[0][key], rtol=0., atol=0.)

    def test_packed_subset_loads_with_spawn_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            loose, packed = root / "loose", root / "packed"
            names, entries = [], []
            for index in range(4):
                name = f"mini-map_window-{index:03d}.npz"
                path = loose / name
                _write_npz(path, token=name.removesuffix(".npz").split("_")[-1], marker=index + 1.)
                names.append(name)
                entries.append((name, path.read_bytes()))
            pack_manifest = _write_pack(packed, [(0, entries[:2]), (1, entries[2:])])
            train_manifest = root / "train.json"
            train_manifest.write_text(json.dumps([names[3], names[0], names[2]]))
            dataset = NuPlanPrototypeDataset(packed, train_manifest, _config(), pack_manifest=pack_manifest)

            batches = list(DataLoader(dataset, batch_size=1, num_workers=2, multiprocessing_context="spawn"))

            self.assertEqual([batch[3][0] for batch in batches], [names[3], names[0], names[2]])
            self.assertEqual([float(batch[0]["ego_current_state"][0, 0]) for batch in batches], [4., 1., 3.])

    def test_packed_index_out_of_bounds_fails_at_construction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            name = "mini-map_window-001.npz"
            raw_path = root / "loose" / name
            _write_npz(raw_path)
            pack_root = root / "packed"
            pack_manifest = _write_pack(pack_root, [(0, [(name, raw_path.read_bytes())])])
            index_path = pack_root / "0.json"
            index = json.loads(index_path.read_text())
            index["entries"][0]["offset"] = index["pack_size"]
            index_path.write_text(json.dumps(index))
            train_manifest = root / "train.json"
            train_manifest.write_text(json.dumps([name]))

            with self.assertRaisesRegex(ValueError, "outside shard"):
                NuPlanPrototypeDataset(root / "packed", train_manifest, _config(), pack_manifest=pack_manifest)

    def test_packed_short_read_fails_loudly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            name = "mini-map_window-001.npz"
            source = root / "loose" / name
            _write_npz(source)
            pack_root = root / "packed"
            pack_manifest = _write_pack(pack_root, [(0, [(name, source.read_bytes())])])
            train_manifest = root / "train.json"
            train_manifest.write_text(json.dumps([name]))
            dataset = NuPlanPrototypeDataset(pack_root, train_manifest, _config(), pack_manifest=pack_manifest)
            (pack_root / "0.pack").write_bytes(b"")

            with self.assertRaisesRegex(OSError, "Short read"):
                dataset[0]

    def test_full_source_batches_cover_rows_disjointly_and_seed_deterministically(self):
        size, support_size, query_size = 6, 3, 2
        batches = list(full_source_batches(size, support_size, query_size, seed=19, epoch=5))
        repeated = list(full_source_batches(size, support_size, query_size, seed=19, epoch=5))
        self.assertEqual(batches, repeated)
        self.assertEqual([len(batch) for batch in batches], [6])
        self.assertNotEqual(batches, list(full_source_batches(size, support_size, query_size, 19, 6)))

        seen = []
        for batch in batches:
            support, query = batch[:support_size], batch[support_size:]
            self.assertTrue(query)
            self.assertTrue(set(support).isdisjoint(query))
            seen.extend(batch)
        self.assertEqual(sorted(seen), list(range(size)))

        size, support_size, query_size = 26, 4, 3
        batches = list(full_source_batches(size, support_size, query_size, seed=19, epoch=5))
        self.assertEqual([len(batch) for batch in batches], [7, 7, 7, 5])
        seen = []
        for batch in batches:
            support, query = batch[:support_size], batch[support_size:]
            self.assertTrue(query)
            self.assertTrue(set(support).isdisjoint(query))
            seen.extend(batch)
        self.assertEqual(sorted(seen), list(range(size)))

    def test_full_source_cli_coverage_selection_and_patience_on_cpu(self):
        class DummyDecoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.parameters_layer = torch.nn.Linear(1, 1)
                self.decoder = SimpleNamespace(dit=SimpleNamespace(
                    final_layer=SimpleNamespace(proj=torch.nn.ModuleList([
                        torch.nn.Identity(), torch.nn.Linear(1, 1),
                    ]))))

        class DummyPlanner(torch.nn.Module):
            def __init__(self, _config):
                super().__init__()
                self.encoder = torch.nn.Linear(1, 1)
                self.decoder = DummyDecoder()
                self.extra = torch.nn.Parameter(torch.ones(()))

        class DummyConfig(SimpleNamespace):
            def __init__(self):
                super().__init__(**vars(_config()))
                self.observation_normalizer = lambda inputs: inputs

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_root = root / "npz"
            filenames = []
            for index in range(8):
                filename = f"mini-map_window-{index:03d}.npz"
                _write_npz(data_root / filename, token=f"window-{index:03d}", marker=float(index))
                filenames.append(filename)
            manifest = root / "source.json"
            manifest.write_text(json.dumps(filenames))
            args_path = root / "args.json"
            args_path.write_text(json.dumps({"planner": "dp", "diffusion_model_type": "x_start"}))
            val_manifest = root / "val.jsonl"
            val_manifest.write_text("[]\n")
            output = root / "output"
            markers = {name: index for index, name in enumerate(filenames)}
            seen_episodes = []
            validation_spls = iter([0.99] + [0.5] + [0.1] * 20)
            planner_module = types.ModuleType("models.diffusion.planner")
            planner_module.Diffusion_Planner = DummyPlanner
            flow_module = types.ModuleType("models.diffusion.prototype_flow")
            flow_module.PrototypeFlowPlanner = DummyPlanner
            config_module = types.ModuleType("utils.config")
            config_module.Config = lambda *_args, **_kwargs: DummyConfig()

            def train_episode(_model, _optimizer, support_batch, query_batch, _config, _device):
                sx, _, _, support_ids = support_batch
                qx, _, _, query_ids = query_batch
                captured = list(support_ids) + list(query_ids)
                self.assertEqual(len(captured), len(set(captured)))
                self.assertEqual(set(captured), set(filenames))
                for ids, features in ((support_ids, sx), (query_ids, qx)):
                    for sample_id, feature in zip(ids, features["ego_current_state"]):
                        self.assertEqual(float(feature[0]), float(markers[sample_id]))
                seen_episodes.append((list(support_ids), list(query_ids)))
                return {"loss": 1.0}

            def validate(*_args, **_kwargs):
                return [], {"spl": next(validation_spls)}

            argv = [
                "scripts.train_prototype_source", "--args", str(args_path), "--checkpoint", str(root / "dp.pt"),
                "--nuplan-dir", str(data_root), "--nuplan-manifest", str(manifest),
                "--val-navigation-manifest", str(val_manifest), "--scenario-root", str(root),
                "--map-root", str(root), "--output", str(output), "--epochs", "100",
                "--workers", "0", "--device", "cpu", "--support-size", "3", "--query-size", "2",
                "--prototype-count", "2", "--prototype-dim", "2", "--flow-steps", "1",
            ]
            with patch.object(sys, "argv", argv), \
                    patch.dict(sys.modules, {
                        "models.diffusion.planner": planner_module,
                        "models.diffusion.prototype_flow": flow_module,
                        "utils.config": config_module,
                    }), \
                    patch("scripts.train_prototype_source.load_pretrained", return_value={}), \
                    patch("scripts.train_prototype_source.record_source_snapshot", return_value="test-commit"), \
                    patch("scripts.train_prototype_source.train_episode", side_effect=train_episode), \
                    patch("scripts.evaluate_transfer.load_native_tasks", return_value=[{"sample_id": "val"}]), \
                    patch("scripts.evaluate_transfer.validate_native_map"), \
                    patch("scripts.train_transfer.strict_navigation_validate", side_effect=validate), \
                    patch("evaluation.native_navigation.NavigationMap", return_value=object()), \
                    contextlib.redirect_stdout(io.StringIO()):
                from scripts.train_prototype_source import main
                main()

            metrics = json.loads((output / "metrics.json").read_text())
            zero_shot = json.loads((output / "zero_shot.json").read_text())
            best = torch.load(output / "navigation_best.pt", map_location="cpu", weights_only=False)
            epochs = [json.loads(line) for line in (output / "epochs.jsonl").read_text().splitlines()]
            self.assertEqual(zero_shot["metrics"]["spl"], 0.99)
            self.assertEqual(best["epoch"], 5)
            self.assertNotEqual(best["epoch"], 0)
            self.assertEqual(metrics["completed_epochs"], 65)
            self.assertEqual(metrics["stop_reason"], "navigation_patience")
            self.assertEqual(metrics["best_validation"], {"epoch": 5, "spl": 0.5})
            self.assertEqual(metrics["stale_validation_checks"], 8)
            self.assertEqual(len(seen_episodes), 65)
            self.assertEqual(len(epochs), 65)
            self.assertTrue(all(row["epoch_rows"] == len(filenames) for row in epochs))


if __name__ == "__main__":
    unittest.main()
