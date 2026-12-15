"""Behavioral checks for independent 5.4–5.7 shape experiments."""

import math

import pytest


def _planner(variant):
    torch = pytest.importorskip("torch")
    from models.diffusion.dp_prototype import DPPrototypePlanner
    from tests import test_hdp

    config = test_hdp.HDPTests()._config("dp")
    config.planner = "dp_prototype"
    config.prototype_count = 2
    config.prototype_mode = "paired_shape"
    config.dp_sampling_mode = "direct"
    config.future_len = 12
    config.prototype_shape_variant = variant
    config.prototype_shape_centers = [
        [[0.2, 0.0], [0.4, 0.0], [0.6, 0.0], [0.8, 0.0]] + [[0.8, 0.0]] * 8,
        [[0.2, 0.001], [0.4, 0.002], [0.6, 0.003], [0.8, 0.004]] + [[0.8, 0.004]] * 8,
    ]
    if variant == "sinkhorn":
        config.prototype_sinkhorn_epsilon = 0.5
        config.prototype_sinkhorn_iterations = 1000
        config.prototype_sinkhorn_tolerance = 1e-5
    if variant in ("bounded_residual", "semantic_preservation"):
        config.prototype_residual_rank = 4
        config.prototype_residual_bound = 0.1
        config.prototype_residual_smoothness_weight = 0.01
    if variant == "semantic_preservation":
        config.prototype_semantic_margin_fraction = 0.5
        config.prototype_semantic_weight = 1.0
    if variant == "invariant_distillation":
        config.prototype_invariance_hidden_dim = 16
        config.prototype_invariance_weight = 1.0
        config.prototype_invariance_views = [[1., 1.], [.5, 1.], [2., 1.], [1., .5], [1., 2.]]
    return DPPrototypePlanner(config).eval()


def test_sinkhorn_divergence_is_debiased_symmetric_geometry_aware_and_differentiable():
    torch = pytest.importorskip("torch")
    from engine.dp_prototype_training import sinkhorn_divergence

    cost = torch.tensor([[0., 1., 4.], [1., 0., 1.], [4., 1., 0.]], dtype=torch.float64)
    p = torch.tensor([[0.2, 0.3, 0.5]], dtype=torch.float64, requires_grad=True).log()
    q = torch.tensor([[0.5, 0.3, 0.2]], dtype=torch.float64, requires_grad=True).log()
    uniform = torch.full((1, 3), -math.log(3), dtype=torch.float64)
    torch.testing.assert_close(sinkhorn_divergence(uniform, uniform, cost), torch.zeros(1, dtype=torch.float64),
                               atol=1e-10, rtol=0.)
    torch.testing.assert_close(sinkhorn_divergence(p, p, cost), torch.zeros(1, dtype=torch.float64),
                               atol=1e-10, rtol=0.)
    pq = sinkhorn_divergence(p, q, cost, tolerance=1e-10)
    qp = sinkhorn_divergence(q, p, cost, tolerance=1e-10)
    assert pq.item() > 0
    torch.testing.assert_close(pq, qp, atol=1e-10, rtol=1e-10)
    grad_p, grad_q = torch.autograd.grad(pq.sum(), (p, q))
    assert torch.isfinite(grad_p).all() and grad_p.abs().sum() > 0
    assert torch.isfinite(grad_q).all() and grad_q.abs().sum() > 0

    logits_p = torch.tensor([[0.3, -0.2, 0.1]], dtype=torch.float64, requires_grad=True)
    logits_q = torch.tensor([[-0.1, 0.4, -0.3]], dtype=torch.float64, requires_grad=True)
    objective = lambda a, b: sinkhorn_divergence(a.log_softmax(-1), b.log_softmax(-1), cost,
                                                 tolerance=1e-10).sum()
    assert torch.autograd.gradcheck(objective, (logits_p, logits_q), eps=1e-6, atol=2e-5, rtol=2e-4)
    with pytest.raises(ValueError, match="did not converge"):
        sinkhorn_divergence(p.detach(), q.detach(), cost, max_iterations=1, tolerance=1e-14)


def test_sinkhorn_seeded_squared_geometry_batches_have_finite_router_gradients():
    torch = pytest.importorskip("torch")
    from engine.dp_prototype_training import sinkhorn_divergence

    generator = torch.Generator(device="cpu").manual_seed(11)
    centers = torch.randn(32, 2, generator=generator, dtype=torch.float64)
    cost = torch.cdist(centers, centers, p=2).square()
    off_diagonal = ~torch.eye(32, dtype=torch.bool)
    cost = cost / cost[off_diagonal].mean()

    for scale in (1., 5., 20.):
        car_logits = (torch.randn(32, 32, generator=generator, dtype=torch.float64) * scale
                      ).requires_grad_()
        dog_logits = (torch.randn(32, 32, generator=generator, dtype=torch.float64) * scale
                      ).requires_grad_()
        alignment = sinkhorn_divergence(car_logits.log_softmax(-1), dog_logits.log_softmax(-1), cost)
        assert alignment.shape == (32,)
        assert torch.isfinite(alignment).all()
        alignment.mean().backward()
        for logits in (car_logits, dog_logits):
            assert logits.grad is not None
            assert torch.isfinite(logits.grad).all()
            assert logits.grad.abs().sum() > 0


def test_residual_variant_starts_at_fixed_anchors_and_stays_within_arc_length_bound():
    torch = pytest.importorskip("torch")
    baseline = _planner("baseline")
    residual = _planner("bounded_residual")
    residual.load_state_dict(baseline.state_dict(), strict=False)
    from tests import test_hdp
    baseline_inputs = {key: value[:1] for key, value in test_hdp.HDPTests()._inputs().items()}
    noise = torch.zeros(1, residual.predicted_neighbor_num, residual.future_len, 4)
    sampled = torch.zeros(1, 1 + residual.predicted_neighbor_num, residual.future_len, 4)
    sampled[:, 0, :, 0] = 1.
    baseline.sample = lambda inputs, initial, with_grad=False: sampled
    residual.sample = lambda inputs, initial, with_grad=False: sampled
    anchors = residual.noise_templates.detach().clone()
    zero_residual, details = residual.template_predictions(
        baseline_inputs, torch.tensor([0]), noise, with_grad=True, domain="car", return_shape_details=True)
    baseline_prediction = baseline.template_predictions(baseline_inputs, torch.tensor([0]), noise, domain="car")
    torch.testing.assert_close(zero_residual, baseline_prediction, rtol=0., atol=0.)
    torch.testing.assert_close(details["shape_path"], anchors[:1, :, :2])

    with torch.no_grad():
        residual.domain_residual_heads["car"].bias.fill_(4.)
    prediction, details = residual.template_predictions(
        baseline_inputs, torch.tensor([0]), noise, with_grad=True, domain="car", return_shape_details=True)
    delta = details["shape_path"] - anchors[:1, :, :2]
    assert torch.linalg.vector_norm(delta, dim=-1).max() <= residual.shape_residual_limit[0] + 1e-7
    prediction[:, 0, :, :2].square().sum().backward()
    grad = residual.domain_residual_heads["car"].bias.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    torch.testing.assert_close(residual.noise_templates.detach(), anchors, rtol=0., atol=0.)


def test_semantic_margin_penalizes_a_real_center_crossing_and_has_gradient():
    torch = pytest.importorskip("torch")
    from engine.dp_prototype_training import _shape_sample_terms
    from tests import test_hdp

    model = _planner("semantic_preservation")
    inputs = {key: value[:1] for key, value in test_hdp.HDPTests()._inputs().items()}
    target = torch.zeros(1, 12, 4)
    target[0, :, 0] = torch.linspace(0.2, 0.8, 12)
    mask = torch.ones(1, 12, dtype=torch.bool)
    noise = torch.zeros(1, model.predicted_neighbor_num, 12, 4)
    model.sample = lambda inputs, initial, with_grad=False: torch.zeros(1, 1 + model.predicted_neighbor_num, 12, 4)
    with torch.no_grad():
        model.domain_residual_heads["car"].bias[0::2].fill_(4.)
    *_, auxiliary, metrics = _shape_sample_terms(model, (inputs, target, mask), noise, "car")
    assert metrics["prototype_semantic_margin"].item() > 0
    auxiliary.mean().backward()
    grad = model.domain_residual_heads["car"].bias.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_invariance_views_change_teacher_inputs_without_mutating_ground_truth_and_infer_without_future():
    torch = pytest.importorskip("torch")
    from datasets.transforms.trajectory_shape import trajectory_time_views
    from engine.dp_prototype_training import _shape_sample_terms
    from tests import test_hdp

    model = _planner("invariant_distillation")
    target = torch.zeros(1, 12, 4)
    target[0, :10, 0] = torch.linspace(0.1, 1.0, 10)
    target[0, :10, 1] = torch.linspace(0.0, 0.5, 10).square()
    target[0, 10:] = 77.
    mask = torch.tensor([[True] * 10 + [False, False]])
    original = target.clone()
    views = trajectory_time_views(target[..., :2], mask, 12, model.invariance_views)
    assert views.shape == (1, 5, 12, 2)
    assert torch.unique(views, dim=1).shape[1] > 1
    torch.testing.assert_close(target, original, rtol=0., atol=0.)

    inputs = {key: value[:1] for key, value in test_hdp.HDPTests()._inputs().items()}
    noise = torch.zeros(1, model.predicted_neighbor_num, 12, 4)
    model.sample = lambda inputs, initial, with_grad=False: torch.zeros(1, 1 + model.predicted_neighbor_num, 12, 4)
    teacher_features = []
    hook = model.trajectory_shape_encoder[0].register_forward_pre_hook(
        lambda _module, args: teacher_features.append(args[0].detach().clone()))
    *_, auxiliary, metrics = _shape_sample_terms(model, (inputs, target, mask), noise, "car")
    hook.remove()
    assert len(teacher_features) == 1
    assert teacher_features[0].shape == (5, model.future_len * 2)
    assert torch.unique(teacher_features[0], dim=0).shape[0] == 5
    auxiliary.mean().backward()
    assert torch.isfinite(auxiliary).all()
    assert model.trajectory_shape_encoder[-1].weight.grad is not None
    assert model.router.weight.grad is not None

    model.eval()
    called = []
    model.trajectory_shape_encoder.register_forward_hook(lambda *_: called.append(True))
    with torch.no_grad():
        result = model(inputs)
    assert torch.isfinite(result[1]["prediction"]).all()
    assert not called


@pytest.mark.parametrize("variant", ["baseline", "sinkhorn", "bounded_residual",
                                      "invariant_distillation", "semantic_preservation"])
def test_variant_checkpoint_is_strict_and_records_its_model_args(variant, tmp_path):
    torch = pytest.importorskip("torch")
    from engine.checkpoint import load_pretrained

    model = _planner(variant)
    args = {"prototype_mode": "paired_shape", "prototype_shape_variant": variant,
            "prototype_shape_centers": model.noise_templates[..., :2].tolist(),
            "future_len": 12, "prototype_count": 2, "diffusion_model_type": "x_start"}
    if variant == "baseline":
        args.pop("prototype_shape_variant")
    path = tmp_path / "variant.pt"
    torch.save({"model": model.state_dict(), "model_args": args}, path)
    restored = _planner(variant)
    load_pretrained(restored, path, "model", args)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value)
    wrong_variant = "baseline" if variant != "baseline" else "sinkhorn"
    wrong_args = dict(args)
    if wrong_variant == "baseline":
        wrong_args.pop("prototype_shape_variant", None)
    else:
        wrong_args["prototype_shape_variant"] = wrong_variant
    with pytest.raises((ValueError, RuntimeError)):
        load_pretrained(_planner(wrong_variant), path, "model", wrong_args)
