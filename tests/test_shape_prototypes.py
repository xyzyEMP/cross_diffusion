import json

import numpy as np
import pytest

from datasets.transforms.trajectory_shape import SHAPE_FORMAT, canonicalize_trajectory, load_shape_prototypes
from scripts.build_shape_prototypes import _iter_shapes, _lloyd, _load_shape, main


def test_canonicalize_is_invariant_to_sampling_density_and_scale():
    sparse = np.array([[1.0, 0.0], [1.0, 1.0]])
    dense = np.array([[0.5, 0.0], [1.0, 0.0], [1.0, 0.25], [1.0, 0.5], [1.0, 0.75], [1.0, 1.0]])
    a = canonicalize_trajectory(sparse, np.ones(2, dtype=bool), 8)
    b = canonicalize_trajectory(dense * 3.0, np.ones(6, dtype=bool), 8)
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("turn_length", [4.0, 5.0])
def test_shape_ends_on_first_frame_reaching_eight_meters(turn_length):
    xy = np.array([[4., 0.], [4., turn_length], [0., turn_length]])
    shape = canonicalize_trajectory(xy, np.ones(3, dtype=bool), 2)
    length = 4.0 + turn_length
    np.testing.assert_allclose(shape, [[4 / length, 0.5 - 4 / length], [4 / length, turn_length / length]])


def test_shape_limits_frames_and_zeros_only_short_arc_lengths():
    xy = np.zeros((81, 2))
    xy[79:, 0] = [0.1, 10.]
    mask = np.ones(81, dtype=bool)
    np.testing.assert_array_equal(canonicalize_trajectory(xy, mask, 2), np.zeros((2, 2)))
    xy[78:, 0] = [0.06, 0., 10.]
    np.testing.assert_allclose(canonicalize_trajectory(xy, mask, 2), [[0.5, 0.], [0., 0.]])


def test_closed_loop_and_zero_length_are_finite():
    closed = np.array([[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
    result = canonicalize_trajectory(closed, np.ones(4, dtype=bool), 12)
    assert np.isfinite(result).all()
    zero = canonicalize_trajectory(np.zeros((3, 2)), np.ones(3, dtype=bool), 12)
    np.testing.assert_array_equal(zero, np.zeros((12, 2), dtype=np.float32))


def test_mask_prefix_validation_and_padding(tmp_path):
    with pytest.raises(ValueError, match="contiguous true prefix"):
        canonicalize_trajectory(np.zeros((3, 2)), np.array([True, False, True]), 4)
    with pytest.raises(ValueError, match="finite"):
        canonicalize_trajectory(np.array([[np.nan, 0.0]]), np.array([True]), 4)

    sample = tmp_path / "short.npz"
    future = np.zeros((80, 3), dtype=np.float32)
    future[0, 0] = 1.
    np.savez(sample, ego_agent_future=future, ego_future_valid_mask=np.arange(80) < 1)
    assert _load_shape(sample, 4, "short").shape == (4, 2)
    np.savez(sample, ego_agent_future=future, ego_future_valid_mask=np.isin(np.arange(80), [0, 2]))
    with pytest.raises(ValueError, match="contiguous true prefix"):
        _load_shape(sample, 4, "bad-mask")


def test_full_lloyd_two_clusters_is_reproducible_and_rejects_bad_inputs():
    torch = pytest.importorskip("torch")
    shapes = np.array([[0.0, 0.0], [0.0, 0.1], [10.0, 10.0], [10.0, 10.1]], dtype=np.float32)
    one, fit_one = _lloyd(torch, shapes, 2, np.random.default_rng(11), torch.device("cpu"), 20, 1e-6, 2)
    two, fit_two = _lloyd(torch, shapes, 2, np.random.default_rng(11), torch.device("cpu"), 20, 1e-6, 2)
    np.testing.assert_array_equal(one, two)
    assert fit_one == fit_two
    assert fit_one["converged"] and sorted(fit_one["cluster_counts"]) == [2, 2]
    with pytest.raises(ValueError, match="fewer than 2 distinct"):
        _lloyd(torch, np.zeros((3, 2), dtype=np.float32), 2, np.random.default_rng(11),
               torch.device("cpu"), 20, 1e-6, 2)


def test_parallel_dictionary_matches_serial_in_manifest_order(tmp_path):
    pytest.importorskip("torch")
    source = tmp_path / "source"
    source.mkdir()
    entries = []
    for index, angle in enumerate(np.linspace(0.0, 1.5, 11)):
        entry = f"sample_{index}.npz"
        direction = np.array([np.cos(angle), np.sin(angle), 0.0], dtype=np.float32)
        future = np.zeros((80, 3), dtype=np.float32)
        future[:4] = np.arange(1, 5, dtype=np.float32)[:, None] * direction[None, :]
        np.savez_compressed(source / entry, ego_agent_future=future, ego_future_valid_mask=np.arange(80) < 4)
        entries.append(entry)
    entries = entries[::-1]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(entries), encoding="utf-8")
    records = []
    arrays = []
    for workers in (1, 4):
        output = tmp_path / f"workers_{workers}"
        main(["--npz-dir", str(source), "--manifest", str(manifest),
              "--output", str(output), "--prototype-count", "2", "--num-points", "4",
              "--max-iterations", "5", "--chunk-size", "3", "--workers", str(workers)])
        arrays.append(np.load(output / "shapes.npy", allow_pickle=False))
        record = json.loads((output / "prototypes.json").read_text(encoding="utf-8"))
        assert record.pop("read_workers") == workers
        saved_manifest = record.pop("source_manifest")
        with open(saved_manifest, encoding="utf-8") as stream:
            assert json.load(stream) == entries
        records.append(record)
    expected = np.stack([_load_shape(source / entry, 4, entry) for entry in entries])
    np.testing.assert_array_equal(arrays[0], expected)
    np.testing.assert_array_equal(arrays[1], arrays[0])
    assert records[1] == records[0]


def test_parallel_shape_loading_propagates_sample_errors(tmp_path):
    np.savez_compressed(tmp_path / "bad.npz", unrelated=np.zeros(1))
    with pytest.raises(ValueError, match="bad.npz: missing ego_agent_future"):
        list(_iter_shapes(tmp_path, ["bad.npz"], 4, 2))


def test_load_shape_prototypes_checks_shape_finiteness_and_distinctness(tmp_path):
    path = tmp_path / "prototypes.json"
    value = {"format": SHAPE_FORMAT, "count": 2, "num_points": 2,
             "centers": [[[0.0, 0.0], [1.0, 0.0]], [[0.0, 0.0], [0.0, 1.0]]]}
    path.write_text(json.dumps(value))
    assert load_shape_prototypes(path)["count"] == 2
    path.write_text(json.dumps(dict(value, format="nuplan_arc_length_shapes_v1")))
    with pytest.raises(ValueError, match="prototype format"):
        load_shape_prototypes(path)
    value["centers"][1] = value["centers"][0]
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="exactly identical"):
        load_shape_prototypes(path)
