from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import evaluate_nuplan


SEQUENTIAL_TARGET = "nuplan.planning.utils.multithreading.worker_sequential.Sequential"


class EvaluateNuPlanTests(unittest.TestCase):
    def test_main_rejects_incorrect_tracker_numerics_before_instantiation(self):
        cfg = SimpleNamespace(
            worker=SimpleNamespace(_target_=SEQUENTIAL_TARGET),
            simulation_log_main_path=None,
            planner=SimpleNamespace(diffusion_planner_dp=object()),
        )

        with patch.object(evaluate_nuplan, "get_velocity_curvature_profiles_with_derivatives_from_poses",
                          return_value=([1000.], [0.], [0.], [0.])), \
             patch.object(evaluate_nuplan, "instantiate") as instantiate, \
             patch.object(evaluate_nuplan.official_simulation, "run_simulation") as run_simulation:
            with self.assertRaisesRegex(RuntimeError, "tracker numerical preflight failed"):
                evaluate_nuplan.main.__wrapped__(cfg)

        instantiate.assert_not_called()
        run_simulation.assert_not_called()

    def test_main_reuses_one_instantiated_planner(self):
        planner_config = object()
        cfg = SimpleNamespace(
            worker=SimpleNamespace(_target_=SEQUENTIAL_TARGET),
            simulation_log_main_path=None,
            planner=SimpleNamespace(diffusion_planner_dp=planner_config),
        )
        planner = object()

        with patch.object(evaluate_nuplan, "instantiate", return_value=planner) as instantiate, \
             patch.object(evaluate_nuplan.official_simulation, "run_simulation") as run_simulation:
            evaluate_nuplan.main.__wrapped__(cfg)

        instantiate.assert_called_once_with(planner_config)
        run_simulation.assert_called_once()
        kwargs = run_simulation.call_args.kwargs
        self.assertIs(kwargs["cfg"], cfg)
        self.assertEqual(len(kwargs["planners"]), 1)
        self.assertIs(kwargs["planners"][0], planner)

    def test_main_rejects_non_sequential_worker_before_instantiation(self):
        cfg = SimpleNamespace(
            worker=SimpleNamespace(_target_="nuplan.planning.utils.multithreading.worker_ray.RayDistributed"),
            simulation_log_main_path=None,
            planner=SimpleNamespace(diffusion_planner_dp=object()),
        )

        with patch.object(evaluate_nuplan, "instantiate") as instantiate, \
             patch.object(evaluate_nuplan.official_simulation, "run_simulation") as run_simulation:
            with self.assertRaisesRegex(ValueError, "worker=sequential"):
                evaluate_nuplan.main.__wrapped__(cfg)

        instantiate.assert_not_called()
        run_simulation.assert_not_called()

    def test_main_rejects_existing_simulation_logs_before_instantiation(self):
        cfg = SimpleNamespace(
            worker=SimpleNamespace(_target_=SEQUENTIAL_TARGET),
            simulation_log_main_path="/previous/simulation/logs",
            planner=SimpleNamespace(diffusion_planner_dp=object()),
        )

        with patch.object(evaluate_nuplan, "instantiate") as instantiate, \
             patch.object(evaluate_nuplan.official_simulation, "run_simulation") as run_simulation:
            with self.assertRaisesRegex(ValueError, "simulation_log_main_path must be null"):
                evaluate_nuplan.main.__wrapped__(cfg)

        instantiate.assert_not_called()
        run_simulation.assert_not_called()


if __name__ == "__main__":
    unittest.main()
