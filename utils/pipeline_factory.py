import torch
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionControlNetPipeline,
    ControlNetModel,
    DDPMScheduler,
    DDIMScheduler,
    EulerDiscreteScheduler,
    DPMSolverMultistepScheduler,
)

SCHEDULER_REGISTRY = {
    "ddpm": DDPMScheduler,
    "ddim": DDIMScheduler,
    "euler": EulerDiscreteScheduler,
    "dpm_multi": DPMSolverMultistepScheduler,
}

def make_sd_pipeline(model_id: str, scheduler_name: str, dtype=torch.float16, device="cuda") -> StableDiffusionPipeline:
    pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
    
    if scheduler_name in SCHEDULER_REGISTRY:
        pipe.scheduler = SCHEDULER_REGISTRY[scheduler_name].from_pretrained(model_id, subfolder="scheduler")
    else:
        raise ValueError(f"Unknown scheduler {scheduler_name}")
        
    pipe = pipe.to(device)
    return pipe

def make_controlnet_pipeline(base_id: str, controlnet_id: str, dtype=torch.float16, device="cuda") -> StableDiffusionControlNetPipeline:
    controlnet = ControlNetModel.from_pretrained(controlnet_id, torch_dtype=dtype)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(base_id, controlnet=controlnet, torch_dtype=dtype)
    pipe = pipe.to(device)
    return pipe
