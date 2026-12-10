from typing import Dict
import torch
import models.diffusion.dpm_solver_pytorch as dpm


def dpm_sampler(
        model: torch.nn.Module, 
        x_T, 
        other_model_params: Dict={}, 
        diffusion_steps=10,

        noise_schedule_params: Dict = {},
        model_wrapper_params: Dict = {},
        dpm_solver_params: Dict = {},
        sample_params: Dict = {},
        with_grad=False,
        denoise_to_zero=True,
        direct_prediction=False,
    ):
    if direct_prediction:
        if denoise_to_zero or model.model_type != "x_start":
            raise ValueError("Direct prediction requires x_start and no terminal denoising")
        if model_wrapper_params.get("guidance_type", "uncond") != "uncond" or sample_params:
            raise ValueError("Direct prediction requires unguided sampling at the original start time")
    
    with torch.set_grad_enabled(with_grad):
        noise_schedule = dpm.NoiseScheduleVP(
            schedule='linear',
            **noise_schedule_params
        )

        model_fn = dpm.model_wrapper(
            model,  # use your noise prediction model here
            noise_schedule,
            model_type=model.model_type,  # or "x_start" or "v" or "score"
            model_kwargs=other_model_params,
            **model_wrapper_params
        )

        dpm_solver = dpm.DPM_Solver(
            model_fn, noise_schedule, algorithm_type="dpmsolver++", **dpm_solver_params) # w.o. dynamic thresholding

        if direct_prediction:
            t = x_T.new_full((x_T.shape[0],), noise_schedule.T)
            sample = model(x_T, t, **other_model_params)
            if dpm_solver.correcting_x0_fn is not None:
                sample = dpm_solver.correcting_x0_fn(sample, t)
            if dpm_solver.correcting_xt_fn is not None:
                sample = dpm_solver.correcting_xt_fn(sample, torch.zeros_like(t), 1)
            return sample

        # Steps in [10, 20] can generate quite good samples.
        # And steps = 20 can almost converge.
        sample_dpm = dpm_solver.sample(
            x_T,
            steps=diffusion_steps,
            order=2,
            skip_type="logSNR",
            method="multistep",
            denoise_to_zero=denoise_to_zero,
            with_grad=with_grad,
            **sample_params
        )

    return sample_dpm
