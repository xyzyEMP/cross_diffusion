"""Goal-directed navigation metrics on nonreactive nuPlan traffic."""

import math

from nuplan.common.actor_state.oriented_box import in_collision
from nuplan.planning.simulation.controller.perfect_tracking import PerfectTrackingController
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

from evaluation.metrics_navigation import goal_progress


REPLAN_STEPS = 10


def rollout(scenario, planner, goal_radius_m):
    if not math.isfinite(goal_radius_m) or goal_radius_m <= 0:
        raise ValueError("goal_radius_m must be finite and positive")
    if not math.isclose(scenario.database_interval, 0.1):
        raise ValueError("Fast nuPlan navigation requires a 0.1 s scenario interval")
    frames = scenario.get_number_of_iterations()
    if frames < 2:
        raise ValueError("A navigation scenario needs at least two timestamps")

    goal = scenario.get_ego_state_at_iteration(frames - 1).center
    controller = PerfectTrackingController(scenario)
    initial_distance = controller.get_state().center.distance_to(goal)
    # Match nuPlan's standard two-second DP history including the current frame.
    history = SimulationHistoryBuffer.initialize_from_scenario(22, scenario, DetectionsTracks)
    planner.initialize(PlannerInitialization(scenario.get_route_roadblock_ids(),
                                             scenario.get_mission_goal(), scenario.map_api))
    iteration = SimulationIteration(scenario.get_time_point(0), 0)
    start_us = iteration.time_point.time_us
    replans = 0
    for step in range(frames):
        ego = controller.get_state()
        observation = scenario.get_tracked_objects_at_iteration(step)
        history.append(ego, observation)
        distance = ego.center.distance_to(goal)
        if not math.isfinite(distance):
            raise ValueError(f"Non-finite goal distance at frame {step}")
        if any(in_collision(ego.car_footprint, obj.box) for obj in observation.tracked_objects):
            reason = "collision"
            break
        if distance <= goal_radius_m:
            reason = "success"
            break
        if step == frames - 1:
            reason = "timeout"
            break
        if step % REPLAN_STEPS == 0:
            lights = list(scenario.get_traffic_light_status_at_iteration(step))
            trajectory = planner.compute_planner_trajectory(PlannerInput(iteration, history, lights))
            replans += 1
        following = SimulationIteration(scenario.get_time_point(step + 1), step + 1)
        if following.time_point <= iteration.time_point:
            raise ValueError(f"Non-increasing timestamps after frame {step}")
        controller.update_state(iteration, following, ego, trajectory)
        iteration = following

    return {
        "success": int(reason == "success"), "collision": int(reason == "collision"),
        "goal_progress": goal_progress(initial_distance, distance), "termination_reason": reason,
        "initial_goal_distance_m": initial_distance, "final_goal_distance_m": distance,
        "replans": replans, "final_step": step, "available_frames": frames,
        "elapsed_scenario_s": (iteration.time_point.time_us - start_us) / 1e6,
    }
