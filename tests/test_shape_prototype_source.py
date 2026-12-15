import pytest
import json
import math
from pathlib import Path

import numpy as np

from datasets.transforms.nuplan_future import prepare_nuplan_future
from scripts.train_shape_prototype_source import main as train_shape_source
from scripts.train_shape_prototype_source import source_batch_scale, source_rank_batches


def _epoch_batches(size, batch_size, world_size, seed, epoch):
    ranks = [list(source_rank_batches(size, batch_size, rank, world_size, seed, epoch))
             for rank in range(world_size)]
    assert len({len(rank_batches) for rank_batches in ranks}) == 1
    global_batches = []
    for batch_index in range(len(ranks[0])):
        indices = []
        counts = []
        global_counts = set()
        for rank_batches in ranks:
            local, local_count, global_count = rank_batches[batch_index]
            assert len(local) >= 1
            assert local_count <= len(local)
            counts.append(local_count)
            global_counts.add(global_count)
            indices.extend(local[:local_count])
        assert len(global_counts) == 1
        assert sum(counts) == global_counts.pop()
        global_batches.append(indices)
    return global_batches


def test_source_rank_batches_cover_each_row_once_and_are_seeded():
    first = _epoch_batches(17, 3, 2, 11, 1)
    repeated = _epoch_batches(17, 3, 2, 11, 1)
    next_epoch = _epoch_batches(17, 3, 2, 11, 2)

    assert first == repeated
    assert first != next_epoch
    assert sorted(index for batch in first for index in batch) == list(range(17))


def test_tail_scaled_rank_gradients_equal_true_global_mean():
    torch = pytest.importorskip("torch")
    size, batch_size, world_size = 8, 2, 3
    batches = [list(source_rank_batches(size, batch_size, rank, world_size, 5, 1))
               for rank in range(world_size)]
    assert [rows[1][1] for rows in batches] == [2, 0, 0]
    assert [rows[1][2] for rows in batches] == [2, 2, 2]

    values = torch.arange(1, size + 1, dtype=torch.float64)
    parameter = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    for batch_index in range(len(batches[0])):
        rank_gradients = []
        global_indices = []
        for rank_batches in batches:
            indices, local_count, global_count = rank_batches[batch_index]
            local_loss = (parameter * values[indices] - 1).square().mean()
            scaled_loss = local_loss * source_batch_scale(local_count, global_count, world_size)
            rank_gradients.append(torch.autograd.grad(scaled_loss, parameter)[0])
            global_indices.extend(indices[:local_count])
        distributed_gradient = torch.stack(rank_gradients).mean()
        global_loss = (parameter * values[global_indices] - 1).square().mean()
        expected_gradient = torch.autograd.grad(global_loss, parameter)[0]
        torch.testing.assert_close(distributed_gradient, expected_gradient)


def _write_source_npz(path, args, token, direction):
    path.parent.mkdir(parents=True, exist_ok=True)
    direction = np.asarray(direction, dtype=np.float32)
    future = np.zeros((args["future_len"], 3), dtype=np.float32)
    for index in range(args["future_len"]):
        future[index, :2] = direction * (index + 1)
        future[index, 2] = math.atan2(direction[1], direction[0])
    fields = dict(
        map_name=np.asarray("mini-map"),
        token=np.asarray(token),
        ego_current_state=np.zeros(10, dtype=np.float32),
        ego_agent_future=future,
        neighbor_agents_future=np.zeros((args["agent_num"], args["future_len"], 3), dtype=np.float32),
        neighbor_agents_past=np.zeros(
            (args["agent_num"], args["time_len"], args["agent_state_dim"]), dtype=np.float32),
        static_objects=np.zeros(
            (args["static_objects_num"], args["static_objects_state_dim"]), dtype=np.float32),
        lanes=np.zeros((args["lane_num"], args["lane_len"], args["lane_state_dim"]), dtype=np.float32),
        lanes_speed_limit=np.zeros((args["lane_num"], 1), dtype=np.float32),
        lanes_has_speed_limit=np.zeros((args["lane_num"], 1), dtype=np.bool_),
        route_lanes=np.zeros((args["route_num"], args["route_len"], args["route_state_dim"]), dtype=np.float32),
        route_lanes_speed_limit=np.zeros((args["route_num"], 1), dtype=np.float32),
        route_lanes_has_speed_limit=np.zeros((args["route_num"], 1), dtype=np.bool_),
    )
    np.savez(path, **prepare_nuplan_future(fields))


@pytest.mark.parametrize("variant,packed", [
    ("baseline", False), ("baseline", True), ("sinkhorn", False), ("bounded_residual", False),
    ("invariant_distillation", False), ("semantic_preservation", False),
])
def test_source_cli_checkpoint_loads_for_paired_shape_training(tmp_path, variant, packed):
    torch = pytest.importorskip("torch")

    from datasets.nuplan_prototype import NuPlanPrototypeDataset
    from datasets.transforms.trajectory_shape import SHAPE_FORMAT
    from engine.checkpoint import load_pretrained
    from engine.dp_prototype_training import PairedShapeTrainingLoss
    from models.diffusion.planner import Diffusion_Planner
    from scripts.train_dp_prototype import initialize_shape_planner
    from utils.config import Config

    args = json.loads(Path("checkpoints/args.json").read_text(encoding="utf-8"))
    args.update(hidden_dim=12, num_heads=3, encoder_depth=1, decoder_depth=1,
                future_len=80, device="cpu", planner="dp")
    args_path = tmp_path / "args.json"
    args_path.write_text(json.dumps(args), encoding="utf-8")

    torch.set_num_threads(1)
    torch.manual_seed(23)
    dp = Diffusion_Planner(Config(str(args_path), None))
    official_checkpoint = tmp_path / "official_dp.pt"
    torch.save({"ema_state_dict": dp.state_dict()}, official_checkpoint)

    data_root = tmp_path / "npz"
    names = []
    directions = ((1., 0.), (0., 1.), (1., 0.))
    for index, direction in enumerate(directions):
        token = f"window-{index:03d}"
        name = f"mini-map_{token}.npz"
        _write_source_npz(data_root / name, args, token, direction)
        names.append(name)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(names), encoding="utf-8")

    centers = [
        [[(index + 1) / args["future_len"], 0.] for index in range(args["future_len"])],
        [[0., (index + 1) / args["future_len"]] for index in range(args["future_len"])],
    ]
    shape_artifact = tmp_path / "shape_prototypes.json"
    shape_artifact.write_text(json.dumps({
        "format": SHAPE_FORMAT,
        "count": 2,
        "num_points": args["future_len"],
        "centers": centers,
        "converged": True,
    }), encoding="utf-8")
    output = tmp_path / "source" / variant
    training_root = data_root
    if packed:
        from scripts.build_shape_prototypes import _load_shape, main as build_dictionary
        from tests.test_prototype_nuplan_source import _write_pack

        training_root = tmp_path / "packed"
        pack_manifest = _write_pack(training_root, [
            (0, [(names[1], (data_root / names[1]).read_bytes()), ("held-out.npz", b"unused")]),
            (1, [(name, (data_root / name).read_bytes()) for name in (names[2], names[0])]),
        ])
        dictionary = tmp_path / "dictionary"
        build_dictionary(["--npz-dir", str(training_root), "--manifest", str(manifest),
                          "--nuplan-pack-manifest", str(pack_manifest), "--output", str(dictionary),
                          "--prototype-count", "2", "--num-points", str(args["future_len"])])
        shape_artifact = dictionary / "prototypes.json"
        manifest = dictionary / "source_manifest.json"
        assert json.loads(manifest.read_text()) == names
        expected = np.stack([_load_shape(data_root / name, args["future_len"], name) for name in names])
        np.testing.assert_array_equal(np.load(dictionary / "shapes.npy"), expected)

    train_shape_source([
        "--args", str(args_path),
        "--checkpoint", str(official_checkpoint),
        "--shape-prototypes", str(shape_artifact),
        "--data-root", str(training_root),
        "--manifest", str(manifest),
        "--output", str(output),
        "--epochs", "1",
        "--learning-rate", "0.0001",
        "--batch-size", "2",
        "--code-commit", "test",
        "--device", "cpu",
        "--shape-variant", variant,
    ])

    run = json.loads((output / "run.json").read_text(encoding="utf-8"))
    progress = json.loads((output / "progress.json").read_text(encoding="utf-8"))
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    initial = torch.load(output / "initial.pt", map_location="cpu", weights_only=False)
    final = torch.load(output / "final.pt", map_location="cpu", weights_only=False)
    assert run["manifest_sample_count"] == 3
    if packed:
        assert run["source_pack_manifest"] == str(pack_manifest)
    assert metrics[0]["samples"] == 3
    assert metrics[0]["updates"] == 2
    assert 0. <= metrics[0]["router_accuracy"] <= 1.
    assert progress["status"] == "complete"
    assert progress["samples_per_epoch"] == 3
    assert progress["updates"] == 2
    assert final["stage"] == "shape_source"
    assert final["model_args"] == json.loads((output / "model_args.json").read_text())
    assert final["shape_prototypes"] == json.loads(shape_artifact.read_text())
    assert final["shape_variant"] == variant
    if variant != "baseline":
        from engine.dp_prototype_training import SHAPE_AUXILIARY_METRICS
        for name in SHAPE_AUXILIARY_METRICS[variant]:
            assert name in metrics[0]
            assert math.isfinite(metrics[0][name])
    if variant in ("bounded_residual", "semantic_preservation"):
        assert "domain_residual_heads.dog.weight" not in run["trainable_parameters"]
    torch.testing.assert_close(final["model"]["noise_templates"],
                               initial["model"]["noise_templates"], rtol=0., atol=0.)

    model, config, model_args = initialize_shape_planner(
        args_path, official_checkpoint, shape_artifact, torch.device("cpu"), shape_variant=variant)
    loaded = load_pretrained(model, output / "final.pt", "model", model_args)
    assert loaded["stage"] == "shape_source"
    model.eval().requires_grad_(True)
    model.noise_templates.requires_grad_(False)
    assert not model.noise_templates.requires_grad
    assert model.domain_adapters["dog"].weight.requires_grad

    dataset = NuPlanPrototypeDataset(data_root, manifest, config)
    raw_inputs, target, mask, _ = dataset[0]
    assert mask.tolist() == [True] * 8 + [False] * 72
    assert not target[8:].any()
    inputs = config.observation_normalizer({key: value.unsqueeze(0) for key, value in raw_inputs.items()})
    car = (inputs, target.unsqueeze(0), mask.unsqueeze(0))
    dog = (inputs, target.unsqueeze(0), mask.unsqueeze(0))
    noise = torch.zeros((1, config.predicted_neighbor_num, config.future_len, 4))
    paired_loss, _ = PairedShapeTrainingLoss(model)(car, dog, (noise, noise))
    paired_loss.backward()
    dog_gradient = model.domain_adapters["dog"].weight.grad
    assert dog_gradient is not None
    assert torch.isfinite(dog_gradient).all()
    assert dog_gradient.abs().sum() > 0
    if variant in ("bounded_residual", "semantic_preservation"):
        assert model.domain_residual_heads["car"].weight.grad is not None
        assert model.domain_residual_heads["dog"].weight.grad is not None
        assert model.domain_residual_heads["car"].weight.grad.abs().sum() > 0
        assert model.domain_residual_heads["dog"].weight.grad.abs().sum() > 0
