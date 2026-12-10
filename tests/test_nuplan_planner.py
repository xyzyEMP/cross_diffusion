from types import SimpleNamespace
import unittest

import numpy as np
import torch

from evaluation.nuplan_planner import NuPlanDPPlanner
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory


class _Normalizer:
    def __init__(self):
        self.calls = 0

    def __call__(self, inputs):
        self.calls += 1
        return {"value": inputs["value"] + 1}


class _Processor:
    future_time_horizon = 8.0

    def __init__(self, inputs):
        self.inputs = inputs
        self.call = None

    def observation_adapter(self, *args):
        self.call = args
        return self.inputs


class _Planner:
    def __call__(self, inputs):
        assert not torch.is_grad_enabled()
        assert torch.equal(inputs["value"], torch.tensor([3.]))
        prediction = torch.zeros(1, 1, 80, 4)
        prediction[..., 2] = 1
        return None, {"prediction": prediction}


class NuPlanDPPlannerTests(unittest.TestCase):
    def ego_state(self, x, y, heading, time_us):
        return EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(x, y, heading),
            rear_axle_velocity_2d=StateVector2D(0., 0.),
            rear_axle_acceleration_2d=StateVector2D(0., 0.),
            tire_steering_angle=0.,
            time_point=TimePoint(time_us),
            vehicle_parameters=get_pacifica_parameters(),
        )

    def planner(self):
        planner = object.__new__(NuPlanDPPlanner)
        planner._config = SimpleNamespace(planner="dp", time_len=21, future_len=80, predicted_neighbor_num=0)
        planner._future_horizon = 8.0
        planner._step_interval = .1
        return planner

    def history(self, count=21, interval=.1):
        states = [self.ego_state(0., 0., 0., i * 100_000) for i in range(count)]
        return SimpleNamespace(ego_states=states, sample_interval=interval)

    def test_relative_prediction_uses_official_rear_axle_transform(self):
        planner = self.planner()
        previous = self.ego_state(10., 20., np.pi / 2, 1_900_000)
        anchor = self.ego_state(10., 20., np.pi / 2, 2_000_000)
        relative_heading = .5
        prediction = torch.zeros(1, 1, 80, 4)
        prediction[0, 0, :, 0] = 1.
        prediction[0, 0, :, 2] = np.cos(relative_heading)
        prediction[0, 0, :, 3] = np.sin(relative_heading)

        trajectory = planner.outputs_to_trajectory({"prediction": prediction}, [previous, anchor])

        self.assertIsInstance(trajectory, InterpolatedTrajectory)
        states = trajectory.get_sampled_trajectory()
        self.assertEqual(len(states), 81)
        np.testing.assert_allclose([states[1].rear_axle.x, states[1].rear_axle.y], [10., 21.], atol=1e-6)
        np.testing.assert_allclose([s.rear_axle.x for s in states[1:]], 10., atol=1e-6)
        np.testing.assert_allclose([s.rear_axle.y for s in states[1:]], 21., atol=1e-6)
        self.assertAlmostEqual(states[1].rear_axle.heading, np.pi / 2 + relative_heading)
        self.assertEqual(states[0].time_us, anchor.time_us)
        self.assertEqual(states[-1].time_us - anchor.time_us, 8_000_000)
        # nuPlan truncates floating-point seconds to integer microseconds.
        np.testing.assert_allclose(np.diff([s.time_us for s in states]), 100_000, rtol=0, atol=1)

    def test_invalid_prediction_shape_and_nonfinite_values_are_rejected(self):
        planner = self.planner()
        history = [self.ego_state(0., 0., 0., 0)]
        for prediction in (torch.zeros(1, 1, 79, 4), torch.full((1, 1, 80, 4), float("nan"))):
            with self.subTest(shape=tuple(prediction.shape)), self.assertRaisesRegex(ValueError, "DP prediction"):
                planner.outputs_to_trajectory({"prediction": prediction}, history)

    def test_prototype_ego_only_output_preserves_official_trajectory_conversion(self):
        planner = self.planner()
        planner._config.planner = "prototype_flow"
        planner._config.predicted_neighbor_num = 10
        history = [self.ego_state(10., 20., np.pi / 2, time_us) for time_us in (1_900_000, 2_000_000)]
        prediction = torch.zeros(1, 1, 80, 4)
        prediction[..., 0] = 1.
        prediction[..., 2] = 1.
        trajectory = planner.outputs_to_trajectory({"prediction": prediction}, history)
        states = trajectory.get_sampled_trajectory()
        np.testing.assert_allclose([states[1].rear_axle.x, states[1].rear_axle.y], [10., 21.], atol=1e-6)
        self.assertEqual(states[-1].time_us - history[-1].time_us, 8_000_000)
        self.assertEqual(planner.name(), "prototype_flow")
        with self.assertRaises(ValueError):
            planner.outputs_to_trajectory({"prediction": prediction.expand(1, 11, 80, 4)}, history)

    def test_compute_uses_dp_normalizer_once_and_forwards_nuplan_inputs(self):
        planner = self.planner()
        history = self.history()
        normalizer = _Normalizer()
        processor = _Processor({"value": torch.tensor([2.])})
        planner._config.observation_normalizer = normalizer
        planner._device = "cpu"
        planner._map_api = object()
        planner._route_roadblock_ids = ["route"]
        planner.data_processor = processor
        planner._planner = _Planner()
        traffic = [object()]
        current_input = SimpleNamespace(history=history, traffic_light_data=traffic)

        result = planner.compute_planner_trajectory(current_input)

        self.assertIsInstance(result, InterpolatedTrajectory)
        self.assertEqual(normalizer.calls, 1)
        self.assertIs(processor.call[0], history)
        self.assertEqual(processor.call[1], traffic)
        self.assertIs(processor.call[2], planner._map_api)
        self.assertEqual(processor.call[3], ["route"])
        self.assertEqual(processor.call[4], "cpu")

    def test_compute_rejects_short_or_wrong_interval_history(self):
        planner = self.planner()
        processor = _Processor({"value": torch.tensor([2.])})
        planner._config.observation_normalizer = _Normalizer()
        planner._device = "cpu"
        planner._map_api = object()
        planner._route_roadblock_ids = []
        planner.data_processor = processor
        planner._planner = _Planner()
        for history in (self.history(20), self.history(interval=.2)):
            with self.subTest(count=len(history.ego_states), interval=history.sample_interval), \
                 self.assertRaisesRegex(ValueError, "21 observed ego states at 0.1-second intervals"):
                planner.compute_planner_trajectory(SimpleNamespace(history=history, traffic_light_data=[]))
        self.assertIsNone(processor.call)


if __name__ == "__main__":
    unittest.main()
