import unittest
from types import SimpleNamespace
from unittest.mock import patch

from evaluation.nuplan_navigation import rollout
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory


class NuPlanFastTests(unittest.TestCase):
    def ego(self, x, t):
        return EgoState.build_from_rear_axle(StateSE2(x, 0., 0.), StateVector2D(0., 0.),
            StateVector2D(0., 0.), 0., TimePoint(t), get_pacifica_parameters())

    def scene(self, goal_x, count=13, observations=None):
        obs = observations or [DetectionsTracks(TrackedObjects([])) for _ in range(count)]
        return SimpleNamespace(database_interval=.1, map_api=object(),
            get_number_of_iterations=lambda: count,
            get_time_point=lambda i: TimePoint(i * 100_000),
            get_ego_state_at_iteration=lambda i: self.ego(goal_x, i * 100_000),
            initial_ego_state=self.ego(100., 0), get_tracked_objects_at_iteration=lambda i: obs[i],
            get_traffic_light_status_at_iteration=lambda i: [], get_mission_goal=lambda: None,
            get_route_roadblock_ids=lambda: [])

    def run_rollout(self, scene, planner):
        def history(*_):
            return SimulationHistoryBuffer.initialize_from_list(
                22, [scene.initial_ego_state], [scene.get_tracked_objects_at_iteration(0)], .1)
        with patch("evaluation.nuplan_navigation.SimulationHistoryBuffer.initialize_from_scenario",
                   side_effect=history):
            return rollout(scene, planner, 2.)

    def test_replans_from_executed_state_and_inclusive_final_radius(self):
        scene = self.scene(114.)
        x_inputs = []

        def plan(planner_input):
            start = planner_input.history.ego_states[-1]
            x_inputs.append(start.rear_axle.x)
            end = self.ego(start.rear_axle.x + 12., start.time_us + 1_200_000)
            return InterpolatedTrajectory([start, end])

        planner = SimpleNamespace(initialize=lambda _: None, compute_planner_trajectory=plan)
        result = self.run_rollout(scene, planner)
        self.assertEqual(x_inputs, [100., 110.])
        self.assertEqual((result["termination_reason"], result["final_step"]), ("success", 12))
        self.assertEqual((result["success"], result["collision"]), (1, 0))
        self.assertAlmostEqual(result["goal_progress"], 12. / 14.)

    def test_collision_precedes_success_and_stops_early(self):
        scene = self.scene(100.)
        footprint = self.ego(100., 0).car_footprint
        collision = SimpleNamespace(box=footprint, tracked_object_type=TrackedObjectType.VEHICLE)
        observations = [DetectionsTracks(TrackedObjects([collision]))] + [
            DetectionsTracks(TrackedObjects([])) for _ in range(12)]
        scene.get_tracked_objects_at_iteration = lambda i: observations[i]
        result = self.run_rollout(scene, SimpleNamespace(initialize=lambda _: None))
        self.assertEqual((result["termination_reason"], result["collision"], result["success"]),
                         ("collision", 1, 0))
        self.assertEqual(result["final_step"], 0)


if __name__ == "__main__":
    unittest.main()
