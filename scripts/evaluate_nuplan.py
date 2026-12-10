"""Run official nuPlan simulations with one DP instance on a sequential worker."""

from pathlib import Path

import hydra
import numpy as np
from hydra.utils import instantiate
from nuplan.planning.script import run_simulation as official_simulation
from nuplan.planning.simulation.controller.tracker.tracker_utils import (
    get_velocity_curvature_profiles_with_derivatives_from_poses,
)


@hydra.main(
    config_path=str(Path(official_simulation.__file__).parent / "config" / "simulation"),
    config_name="default_simulation",
)
def main(cfg):
    if cfg.worker._target_ != "nuplan.planning.utils.multithreading.worker_sequential.Sequential":
        raise ValueError("Sharing one DP planner requires worker=sequential")
    if cfg.simulation_log_main_path is not None:
        raise ValueError("simulation_log_main_path must be null for a new simulation")
    poses = np.zeros((81, 3), dtype=np.float64)
    poses[:, 0] = 0.5 * np.arange(81)
    profiles = get_velocity_curvature_profiles_with_derivatives_from_poses(0.1, poses, 1e-4, 0.01)
    if not all(np.allclose(profile, expected, rtol=1e-8, atol=1e-8)
               for profile, expected in zip(profiles, (5., 0., 0., 0.))):
        raise RuntimeError("nuPlan tracker numerical preflight failed; check NumPy/BLAS before evaluation")
    planner = instantiate(cfg.planner.diffusion_planner_dp)
    official_simulation.run_simulation(cfg=cfg, planners=[planner])


if __name__ == "__main__":
    main()
