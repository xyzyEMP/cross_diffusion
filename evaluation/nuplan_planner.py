"""Run DP or prototype flow with nuPlan's observation and trajectory interfaces."""

import json
from pathlib import Path

import numpy as np
import torch

from hdp_nuplan.data_process.data_processor import DataProcessor
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
from nuplan.planning.simulation.planner.ml_planner.transform_utils import transform_predictions_to_states
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from models.diffusion.planner import Diffusion_Planner
from models.diffusion.prototype_flow import PrototypeFlowPlanner
from models.diffusion.dp_prototype import DPPrototypePlanner
from engine.checkpoint import load_pretrained
from utils.config import Config


class NuPlanDPPlanner(AbstractPlanner):
    def __init__(self, args_file, ckpt_path, device="cuda", checkpoint_weights="model"):
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        self._model_args = json.loads(Path(args_file).read_text())
        self._config = Config(args_file, guidance_fn=None)
        if ((self._config.planner, self._config.diffusion_model_type) not in (
                ("dp", "x_start"), ("prototype_flow", "velocity"), ("dp_prototype", "x_start"))
                or self._config.time_len != 21 or self._config.future_len != 80):
            raise ValueError("nuPlan evaluation requires DP x_start or prototype flow velocity with 21 history and 80 future poses")
        self._config.device = device
        self._device = device
        self._ckpt_path = ckpt_path
        self._checkpoint_weights = checkpoint_weights
        planner_class = {"dp": Diffusion_Planner, "prototype_flow": PrototypeFlowPlanner,
                         "dp_prototype": DPPrototypePlanner}[self._config.planner]
        self._planner = planner_class(self._config)
        self.data_processor = DataProcessor(self._config)
        self._future_horizon = self.data_processor.future_time_horizon
        self._step_interval = self._future_horizon / self._config.future_len

    def name(self):
        return "diffusion_planner_dp" if self._config.planner == "dp" else self._config.planner

    def observation_type(self):
        return DetectionsTracks

    def initialize(self, initialization):
        self._map_api = initialization.map_api
        self._route_roadblock_ids = initialization.route_roadblock_ids
        load_pretrained(self._planner, self._ckpt_path, self._checkpoint_weights, self._model_args)
        self._planner.to(self._device).eval()

    def outputs_to_trajectory(self, outputs, ego_state_history):
        prediction = outputs["prediction"]
        agents = 1 if self._config.planner == "prototype_flow" else 1 + self._config.predicted_neighbor_num
        expected = (1, agents, self._config.future_len, 4)
        if tuple(prediction.shape) != expected or not torch.isfinite(prediction).all():
            raise ValueError(f"DP prediction must be finite with shape {expected}")
        ego = prediction[0, 0].detach().cpu().numpy().astype(np.float64)
        poses = np.column_stack((ego[:, :2], np.arctan2(ego[:, 3], ego[:, 2])))
        states = transform_predictions_to_states(
            poses, ego_state_history, self._future_horizon, self._step_interval
        )
        return InterpolatedTrajectory(states)

    def compute_planner_trajectory(self, current_input):
        history = current_input.history
        if (len(history.ego_states) < self._config.time_len
                or not np.isclose(history.sample_interval, self._step_interval)):
            raise ValueError("DP requires at least 21 observed ego states at 0.1-second intervals")
        inputs = self.data_processor.observation_adapter(
            history, list(current_input.traffic_light_data), self._map_api,
            self._route_roadblock_ids, self._device,
        )
        inputs = self._config.observation_normalizer(inputs)
        with torch.no_grad():
            _, outputs = self._planner(inputs)
        return self.outputs_to_trajectory(outputs, history.ego_states)
