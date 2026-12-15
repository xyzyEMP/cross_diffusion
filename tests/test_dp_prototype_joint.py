import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import torch

from engine.dp_prototype_training import PairedTrainingLoss, paired_router_loss
from tests import test_deformable_prototypes, test_dp_prototype_training


def _joint_ddp_worker(rank, init_file, output_dir, initial_state):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=4,
                            timeout=timedelta(seconds=120))
    try:
        fixture = test_deformable_prototypes.DeformablePrototypeTests()
        torch.manual_seed(313)
        model = test_deformable_prototypes.DeformablePrototypeTests()._model().eval()
        model.load_state_dict(initial_state, strict=True)
        wrapped = DistributedDataParallel(
            PairedTrainingLoss(model, "joint", train_features=True, router_loss_weight=0.7),
            find_unused_parameters=True, broadcast_buffers=False)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        saved = {}
        for update, active_indices in enumerate(([0, 1, 2, 3], [0])):
            optimizer.zero_grad(set_to_none=True)
            record_index = active_indices[rank] if rank < len(active_indices) else active_indices[0]
            inputs = fixture._inputs()
            mask = torch.ones(1, 12, dtype=torch.bool)
            target = torch.full((1, 12, 4), 0.03 * (record_index + 1))
            car = (inputs, target, mask)
            dog = (inputs, target * 0.6 - 0.05, mask)
            posterior = torch.tensor([0.35, 0.65])
            noises = tuple(torch.randn(
                (1, model.predicted_neighbor_num, 12, 4),
                generator=torch.Generator().manual_seed(seed))
                for seed in (401 + record_index, 501 + record_index))
            active = rank < len(active_indices)
            chunks = (torch.arange(0, 1), torch.arange(1, 2))
            for chunk_index, ids_cpu in enumerate(chunks):
                ids = ids_cpu.to(model.noise_templates.device)
                context = wrapped.no_sync() if chunk_index == 0 else torch.enable_grad()
                with context:
                    loss, _ = wrapped(car, dog, noises, posterior, ids,
                                      include_router=(chunk_index == len(chunks) - 1))
                    scale = 4.0 / len(active_indices) if active else 0.0
                    (loss * scale).backward()
            optimizer.step()
            if rank == 0:
                saved[f"update{update}_grad"] = {
                    name: parameter.grad.detach().cpu().clone() if parameter.grad is not None else None
                    for name, parameter in model.named_parameters()}
                saved[f"update{update}_state"] = {
                    name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if rank == 0:
            torch.save(saved, Path(output_dir) / "joint_ddp.pt")
    finally:
        dist.destroy_process_group()


class JointPrototypeTrainingTests(unittest.TestCase):
    def test_chunked_joint_loss_matches_explicit_reconstruction_and_router_formula(self):
        fixture = test_dp_prototype_training.DPPrototypeTrainingTests()
        model = test_dp_prototype_training.ToyDPPrototype()
        car, dog, _ = test_dp_prototype_training._ddp_test_pairs(fixture)[0]
        noises = tuple(torch.randn((1, 1, 3, 4), generator=torch.Generator().manual_seed(seed))
                       for seed in (41, 43))
        temperature = 0.7
        car_error = test_dp_prototype_training.DPPrototypeTrainingTests._direct_errors(model, car, noises[0])
        dog_error = test_dp_prototype_training.DPPrototypeTrainingTests._direct_errors(model, dog, noises[1])
        expected_posterior = (-(car_error + dog_error) / (2 * temperature)).softmax(0).detach()
        router_loss, _ = paired_router_loss(model, car, dog, expected_posterior)
        direct = (expected_posterior * (car_error + dog_error) / 2).sum() + 0.7 * router_loss
        direct.backward()
        expected_grads = {name: parameter.grad.detach().clone()
                          for name, parameter in model.named_parameters() if parameter.grad is not None}
        model.zero_grad(set_to_none=True)
        q = expected_posterior.clone().requires_grad_(True)
        loss_fn = PairedTrainingLoss(model, "joint", router_loss_weight=0.7)
        total = None
        observed_router = []
        for index, start in enumerate((0, 1, 2)):
            include_router = index == 2
            piece, auxiliary = loss_fn(
                car, dog, noises, q.detach(), torch.tensor([start]), include_router=include_router)
            total = piece if total is None else total + piece
            if auxiliary is not None:
                observed_router.append(auxiliary["router_loss"])
        total.backward()
        torch.testing.assert_close(total, direct.detach())
        self.assertEqual(len(observed_router), 1)
        self.assertGreater(observed_router[0].item(), 0)
        self.assertGreater((expected_posterior * (car_error + dog_error) / 2).sum().item(), 0)
        self.assertIsNone(q.grad)
        actual_grads = {name: parameter.grad for name, parameter in model.named_parameters()
                        if parameter.grad is not None}
        self.assertEqual(set(actual_grads), set(expected_grads))
        for name in expected_grads:
            torch.testing.assert_close(actual_grads[name], expected_grads[name], rtol=1e-6, atol=1e-7)

    def test_real_deformable_joint_loss_reaches_all_objectives_and_backbones(self):
        fixture = test_deformable_prototypes.DeformablePrototypeTests()
        model = fixture._model().eval().requires_grad_(True)
        inputs = fixture._inputs()
        mask = torch.ones(1, 12, dtype=torch.bool)
        car = (inputs, torch.full((1, 12, 4), 0.2), mask)
        dog = (inputs, torch.full((1, 12, 4), -0.1), mask)
        noises = (torch.zeros(1, model.predicted_neighbor_num, 12, 4),
                  torch.ones(1, model.predicted_neighbor_num, 12, 4) * 0.1)
        posterior = torch.tensor([0.4, 0.6])
        loss, auxiliary = PairedTrainingLoss(
            model, "joint", train_features=True, router_loss_weight=0.7)(
                car, dog, noises, posterior)
        loss.backward()
        self.assertIsNotNone(auxiliary)
        self.assertGreater(auxiliary["router_loss"].item(), 0)
        groups = (model.noise_templates, model.deformation_basis, model.parameter_head.weight,
                  model.router.weight, model.encoder.encoder.pos_emb.weight,
                  model.decoder.decoder.dit.final_layer.proj[-1].weight)
        for parameter in groups:
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_four_rank_joint_gloo_two_updates_match_serial_group_means(self):
        import torch.multiprocessing as mp

        torch.set_num_threads(1)
        torch.manual_seed(313)
        reference = test_deformable_prototypes.DeformablePrototypeTests()._model().eval()
        initial_state = {key: value.detach().cpu().clone() for key, value in reference.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            init_file = str(Path(directory) / "gloo_init")
            context = mp.get_context("spawn")
            workers = [context.Process(target=_joint_ddp_worker,
                                       args=(rank, init_file, directory, initial_state)) for rank in range(4)]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(120)
                self.assertFalse(worker.is_alive(), "joint Gloo worker timed out")
                self.assertEqual(worker.exitcode, 0)
            actual = torch.load(Path(directory) / "joint_ddp.pt", map_location="cpu", weights_only=True)

        fixture = test_deformable_prototypes.DeformablePrototypeTests()
        reference.load_state_dict(initial_state, strict=True)
        reference_loss = PairedTrainingLoss(reference, "joint", train_features=True,
                                            router_loss_weight=0.7)
        optimizer = torch.optim.Adam(reference.parameters(), lr=1e-4)
        groups = ([0, 1, 2, 3], [0])
        for update, indices in enumerate(groups):
            optimizer.zero_grad(set_to_none=True)
            for record_index in indices:
                inputs = fixture._inputs()
                mask = torch.ones(1, 12, dtype=torch.bool)
                target = torch.full((1, 12, 4), 0.03 * (record_index + 1))
                car = (inputs, target, mask)
                dog = (inputs, target * 0.6 - 0.05, mask)
                posterior = torch.tensor([0.35, 0.65])
                noises = tuple(torch.randn(
                    (1, reference.predicted_neighbor_num, 12, 4),
                    generator=torch.Generator().manual_seed(seed))
                    for seed in (401 + record_index, 501 + record_index))
                rec_total = None
                for chunk_index, start in enumerate((0, 1)):
                    piece, _ = reference_loss(
                        car, dog, noises, posterior, torch.tensor([start]),
                        include_router=(chunk_index == 1))
                    rec_total = piece if rec_total is None else rec_total + piece
                (rec_total / len(indices)).backward()
            for name, parameter in reference.named_parameters():
                expected = parameter.grad
                observed = actual[f"update{update}_grad"][name]
                if expected is None:
                    self.assertIsNone(observed)
                else:
                    torch.testing.assert_close(observed, expected, rtol=3e-4, atol=3e-6,
                                               msg=f"Gradient mismatch: update {update}, {name}")
                    # Adam amplifies FP32 summation differences near zero; check its update with identical gradients.
                    parameter.grad = observed.clone()
            optimizer.step()
            for name, value in reference.state_dict().items():
                torch.testing.assert_close(actual[f"update{update}_state"][name], value,
                                           rtol=0, atol=0, msg=f"Adam update mismatch: update {update}, {name}")

    def test_joint_without_train_dp_is_rejected_before_cuda_setup(self):
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, "-m", "scripts.train_dp_prototype", "--stage", "joint",
             "--args", "unused", "--checkpoint", "unused", "--epochs", "1", "--min-epochs", "1",
             "--learning-rate", "0.0001", "--val-data-root", "unused",
             "--val-manifest", "unused", "--val-task-manifest", "unused", "--cache", "unused",
             "--pairs", "unused", "--output", "unused"],
            text=True, capture_output=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Joint training requires --train-dp", result.stderr)
        self.assertNotIn("CUDA", result.stderr)


if __name__ == "__main__":
    unittest.main()
