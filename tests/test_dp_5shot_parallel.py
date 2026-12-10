import contextlib
import sys
import types
import unittest
from unittest.mock import patch

from scripts import dp_5shot_parallel


class Tensor:
    def cpu(self):
        return self


class Model:
    def __init__(self):
        self.training = True
        self.training_history = []

    def state_dict(self):
        return {"weight": Tensor()}

    def eval(self):
        self.training = False
        return self

    def train(self, value):
        self.training = value
        self.training_history.append(value)


class FakeTorch(types.ModuleType):
    def __init__(self):
        super().__init__("torch")
        self.fork_devices = []
        self.cuda = types.SimpleNamespace(current_device=lambda: 4)

        @contextlib.contextmanager
        def fork_rng(**kwargs):
            self.fork_devices.append(kwargs["devices"])
            yield

        self.random = types.SimpleNamespace(fork_rng=fork_rng)

    @staticmethod
    def save(value, stream):
        stream.write(b"weights")

    @staticmethod
    def load(stream, map_location=None):
        return {"weight": Tensor()}


class ParallelSamplingTest(unittest.TestCase):
    def _worker_modules(self, configs, rollout_modes):
        torch = FakeTorch()
        evaluation = types.ModuleType("evaluation.native_navigation")
        evaluation.NavigationMap = lambda root: object()
        models = types.ModuleType("models.diffusion.planner")

        class Planner:
            def __init__(self, config):
                configs.append(config)

            def load_state_dict(self, state, strict):
                pass

            def cuda(self):
                return self

            def eval(self):
                return self

        models.Diffusion_Planner = Planner
        config_module = types.ModuleType("utils.config")

        class Config:
            def __init__(self, path, extra):
                self.dp_sampling_mode = "legacy"

        config_module.Config = Config
        transfer = types.ModuleType("scripts.evaluate_transfer")
        transfer.aggregate = lambda rows: None
        modules = {
            "torch": torch,
            "evaluation.native_navigation": evaluation,
            "models.diffusion.planner": models,
            "utils.config": config_module,
            "scripts.evaluate_transfer": transfer,
        }
        return modules

    def test_worker_uses_handed_off_mode_even_when_args_default_to_legacy(self):
        configs, rollout_modes = [], []
        modules = self._worker_modules(configs, rollout_modes)

        def rollout(model, config, navigation, tasks, seeds):
            rollout_modes.append(config.dp_sampling_mode)
            return []

        with patch.dict(sys.modules, modules), patch.object(dp_5shot_parallel, "rollout_rows", rollout):
            dp_5shot_parallel.worker("1", "old-args.json", "map", b"weights", [], [], "direct")
            dp_5shot_parallel.worker("1", "old-args.json", "map", b"weights", [], [], "legacy")

        self.assertEqual([c.dp_sampling_mode for c in configs], ["direct", "legacy"])
        self.assertEqual(rollout_modes, ["direct", "legacy"])

    def test_evaluator_submits_effective_mode_and_restores_model_state(self):
        torch = FakeTorch()
        module = types.ModuleType("scripts.evaluate_transfer")
        module.aggregate = lambda rows: None
        submitted = []

        class Future:
            def result(self):
                return [dict(inference_seed=7, sample_id="b", included_in_denominator=True)]

        class Pool:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def submit(self, function, *args):
                submitted.append((function, args))
                return Future()

        model = Model()
        config = types.SimpleNamespace(dp_sampling_mode="direct")
        records = [{"sample_id": "a"}, {"sample_id": "b"}]

        def rollout(model, config, navigation, tasks, seeds):
            return [dict(inference_seed=seed, sample_id=record["sample_id"],
                         included_in_denominator=True)
                    for seed in seeds for _, record in tasks]

        with patch.dict(sys.modules, {"torch": torch, "scripts.evaluate_transfer": module}), \
                patch.object(dp_5shot_parallel, "ProcessPoolExecutor", Pool), \
                patch.object(dp_5shot_parallel, "rollout_rows", rollout):
            evaluate = dp_5shot_parallel.evaluator(["0", "1"], "args.json", "map")
            result = evaluate(model, config, records, object(), [7])

        self.assertEqual(submitted[0][0], dp_5shot_parallel.worker)
        self.assertEqual(submitted[0][1][-1], "direct")
        self.assertEqual([row["sample_id"] for row in result[0]], ["a", "b"])
        self.assertEqual(len(result), 2)
        self.assertTrue(model.training)
        self.assertEqual(model.training_history, [True])

    def test_evaluator_defaults_missing_mode_to_legacy(self):
        torch = FakeTorch()
        module = types.ModuleType("scripts.evaluate_transfer")
        module.aggregate = lambda rows: None
        submitted = []

        class Future:
            def result(self):
                return [dict(inference_seed=3, sample_id="b", included_in_denominator=True)]

        class Pool:
            def __init__(self, *args, **kwargs): pass
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def submit(self, function, *args):
                submitted.append(args[-1])
                return Future()

        model = Model()
        config = types.SimpleNamespace()

        def rollout(model, config, navigation, tasks, seeds):
            return [dict(inference_seed=seed, sample_id=record["sample_id"],
                         included_in_denominator=True)
                    for seed in seeds for _, record in tasks]

        with patch.dict(sys.modules, {"torch": torch, "scripts.evaluate_transfer": module}), \
                patch.object(dp_5shot_parallel, "ProcessPoolExecutor", Pool), \
                patch.object(dp_5shot_parallel, "rollout_rows", rollout):
            dp_5shot_parallel.evaluator(["0", "1"], "args.json", "map")(
                model, config, [{"sample_id": "a"}, {"sample_id": "b"}], object(), [3]
            )

        self.assertEqual(submitted, ["legacy"])

    def test_distributed_evaluator_shards_gathers_orders_and_restores_state(self):
        torch = FakeTorch()
        module = types.ModuleType("scripts.evaluate_transfer")
        module.aggregate = lambda rows: ("aggregate", len(rows))
        dist = types.ModuleType("torch.distributed")
        dist.get_world_size = lambda: 2
        dist.get_rank = lambda: 0
        gathered_rows = []

        def all_gather_object(gathered, local_rows):
            gathered_rows.extend(local_rows)
            gathered[:] = [local_rows, [dict(inference_seed=5, sample_id="b",
                                             included_in_denominator=True)]]

        dist.all_gather_object = all_gather_object
        torch.distributed = dist
        model = Model()
        config = types.SimpleNamespace(dp_sampling_mode="joint")
        seen = []
        records = [dict(sample_id=key) for key in ("a", "b", "c")]

        def rollout(actual_model, actual_config, navigation, tasks, seeds):
            seen.append((actual_model.training, actual_config.dp_sampling_mode,
                         [index for index, _ in tasks], list(seeds)))
            return [dict(inference_seed=seed, sample_id=record["sample_id"],
                         included_in_denominator=True)
                    for seed in seeds for _, record in tasks]

        with patch.dict(sys.modules, {"torch": torch, "torch.distributed": dist,
                                      "scripts.evaluate_transfer": module}), \
                patch.object(dp_5shot_parallel, "rollout_rows", rollout):
            result = dp_5shot_parallel.distributed_evaluate(model, config, records, object(), [5])

        self.assertEqual(seen, [(False, "joint", [0, 2], [5])])
        self.assertEqual(gathered_rows, [dict(inference_seed=5, sample_id=key,
                                              included_in_denominator=True)
                                         for key in ("a", "c")])
        self.assertEqual([row["sample_id"] for row in result[0]], ["a", "b", "c"])
        self.assertEqual(result[1], ("aggregate", 3))
        self.assertEqual(len(result), 2)
        self.assertEqual(torch.fork_devices, [[4]])
        self.assertTrue(model.training)
        self.assertEqual(model.training_history, [True])

    def test_distributed_evaluator_rejects_missing_and_incomplete_rows(self):
        torch = FakeTorch()
        module = types.ModuleType("scripts.evaluate_transfer")
        module.aggregate = lambda rows: None
        dist = types.ModuleType("torch.distributed")
        dist.get_world_size = lambda: 1
        dist.get_rank = lambda: 0
        dist.all_gather_object = lambda gathered, rows: gathered.__setitem__(slice(None), [rows])
        torch.distributed = dist
        model = Model()
        records = [dict(sample_id="a"), dict(sample_id="b")]

        with patch.dict(sys.modules, {"torch": torch, "torch.distributed": dist,
                                      "scripts.evaluate_transfer": module}), \
                patch.object(dp_5shot_parallel, "rollout_rows", lambda *args: []):
            with self.assertRaisesRegex(ValueError, "Incorrect parallel navigation coverage"):
                dp_5shot_parallel.distributed_evaluate(model, object(), records, object(), [1])

        def incomplete(*args):
            return [dict(inference_seed=1, sample_id="a", included_in_denominator=False),
                    dict(inference_seed=1, sample_id="b", included_in_denominator=True)]

        with patch.dict(sys.modules, {"torch": torch, "torch.distributed": dist,
                                      "scripts.evaluate_transfer": module}), \
                patch.object(dp_5shot_parallel, "rollout_rows", incomplete):
            with self.assertRaisesRegex(ValueError, "Input failure in validation"):
                dp_5shot_parallel.distributed_evaluate(model, object(), records, object(), [1])


if __name__ == "__main__":
    unittest.main()
