import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

import scripts.train_transfer as train_transfer


PAIRS = [
    {"target_x": 0.2, "target_y": -0.3, "source_x": 0.5, "source_y": 0.1},
    {"target_x": -0.4, "target_y": 0.2, "source_x": 0.3, "source_y": -0.2},
    {"target_x": 0.7, "target_y": 0.4, "source_x": -0.6, "source_y": 0.3},
    {"target_x": -0.1, "target_y": -0.5, "source_x": 0.8, "source_y": 0.2},
    {"target_x": 0.9, "target_y": 0.1, "source_x": -0.2, "source_y": -0.4},
]


class ToyTransferModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.target = torch.nn.Linear(1, 1)
        self.source = torch.nn.Linear(1, 1)
        with torch.no_grad():
            self.target.weight.fill_(0.25)
            self.target.bias.fill_(-0.1)
            self.source.weight.fill_(-0.3)
            self.source.bias.fill_(0.2)


def toy_transfer_step(model, _config, _dataset, pair, _method, _generator):
    target_x = model.target.weight.new_tensor([[pair["target_x"]]])
    target_y = model.target.weight.new_tensor([[pair["target_y"]]])
    source_x = model.source.weight.new_tensor([[pair["source_x"]]])
    source_y = model.source.weight.new_tensor([[pair["source_y"]]])
    loss = (model.target(target_x) - target_y).square().mean()
    loss = loss + (model.source(source_x) - source_y).square().mean()
    return loss, {"toy_loss": float(loss.detach())}


def _snapshot_gradients(model):
    return [parameter.grad.detach().clone() for parameter in model.parameters()]


def _ddp_worker(rank, init_file, result_queue):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=Path(init_file).as_uri(), rank=rank, world_size=4
    )
    model = ToyTransferModel()
    loss_module = train_transfer.DistributedTransferLoss(
        model, config=None, dataset=None, method="joint", generator=None, world_size=4
    )
    ddp_loss = DistributedDataParallel(
        loss_module, broadcast_buffers=False, find_unused_parameters=True
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
    with patch.object(train_transfer, "transfer_step", wraps=toy_transfer_step) as transfer:
        for start in (0, 4):
            batch = PAIRS[start:start + 4]
            pair = batch[rank] if rank < len(batch) else None
            optimizer.zero_grad(set_to_none=True)
            loss, _ = ddp_loss(pair, len(batch))
            loss.backward()
            gradients = _snapshot_gradients(model)
            optimizer.step()
            if rank == 0:
                # Rank zero's gradients are the same all-reduced gradients on every rank.
                if start == 0:
                    first_gradients = gradients
                else:
                    second_gradients = gradients
        call_count = transfer.call_count
    rank_state = [parameter.detach().clone() for parameter in model.parameters()]
    gathered = [None] * 4
    dist.all_gather_object(gathered, (call_count, rank_state))
    if rank == 0:
        plain = lambda tensors: [tensor.tolist() for tensor in tensors]
        result_queue.put((plain(first_gradients), plain(second_gradients),
                          [(count, plain(parameters)) for count, parameters in gathered]))
    dist.destroy_process_group()


def _serial_reference():
    model = ToyTransferModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
    gradients = []
    for start, stop in ((0, 4), (4, 5)):
        optimizer.zero_grad(set_to_none=True)
        losses = [toy_transfer_step(model, None, None, pair, "joint", None)[0]
                  for pair in PAIRS[start:stop]]
        torch.stack(losses).mean().backward()
        gradients.append(_snapshot_gradients(model))
        optimizer.step()
    parameters = [parameter.detach().clone() for parameter in model.parameters()]
    return gradients, parameters


class DistributedTransferLossCPUTest(unittest.TestCase):
    def test_gloo_four_rank_updates_match_serial_4_plus_1(self):
        self.assertTrue(dist.is_gloo_available())
        expected_gradients, expected_parameters = _serial_reference()
        with tempfile.TemporaryDirectory(prefix="cross_diffusion_transfer_ddp_") as tmp:
            init_file = os.path.join(tmp, "gloo_init")
            result_queue = mp.get_context("spawn").SimpleQueue()
            mp.spawn(_ddp_worker, args=(init_file, result_queue), nprocs=4, join=True)
            first_gradients, second_gradients, gathered = result_queue.get()

        actual_gradients = (first_gradients, second_gradients)
        for update in range(2):
            for actual, expected in zip(actual_gradients[update], expected_gradients[update]):
                torch.testing.assert_close(torch.tensor(actual), expected, rtol=1e-6, atol=1e-7)
        self.assertEqual([item[0] for item in gathered], [2, 1, 1, 1])
        for rank_state in (item[1] for item in gathered):
            for actual, expected in zip(rank_state, expected_parameters):
                torch.testing.assert_close(torch.tensor(actual), expected, rtol=1e-6, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
