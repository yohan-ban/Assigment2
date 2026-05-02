import os
import json
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import torch
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
from controlnet_aux import HEDdetector
from utils.seed import set_global_seed
from utils.viz import make_grid
from utils.metrics import CLIPScorer, edge_preservation

BASE_MODEL = "runwayml/stable-diffusion-v1-5"
CANNY_ID = "lllyasviel/sd-controlnet-canny"
SOFTEDGE_ID = "lllyasviel/control_v11p_sd15_softedge"
SEED = 42

def load_pipelines(device="cuda"):
    print("Loading ControlNet models...")
    canny_controlnet = ControlNetModel.from_pretrained(CANNY_ID, torch_dtype=torch.float16)
    softedge_controlnet = ControlNetModel.from_pretrained(SOFTEDGE_ID, torch_dtype=torch.float16)
    
    canny_pipe = StableDiffusionControlNetPipeline.from_pretrained(
        BASE_MODEL, controlnet=canny_controlnet, torch_dtype=torch.float16, safety_checker=None
    ).to(device)
    canny_pipe.scheduler = UniPCMultistepScheduler.from_config(canny_pipe.scheduler.config)
    
    softedge_pipe = StableDiffusionControlNetPipeline.from_pretrained(
        BASE_MODEL, controlnet=softedge_controlnet, torch_dtype=torch.float16, safety_checker=None
    ).to(device)
    softedge_pipe.scheduler = UniPCMultistepScheduler.from_config(softedge_pipe.scheduler.config)
    
    return canny_pipe, softedge_pipe

def prepare_canny(image_path: str, low=100, high=200):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (512, 512))
    edge = cv2.Canny(image, low, high)
    edge = np.stack([edge, edge, edge], axis=2)
    return Image.fromarray(edge)

def prepare_hed(image_path: str, hed_detector):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((512, 512))
    return hed_detector(image)

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    canny_pipe, softedge_pipe = load_pipelines(device)
    hed_detector = HEDdetector.from_pretrained("lllyasviel/Annotators").to(device)
    clip_scorer = CLIPScorer(device=device)
    
    out_dir = "outputs/part3"
    os.makedirs(os.path.join(out_dir, "comparisons"), exist_ok=True)
    
    with open("data/part3_data/pairs.json", "r", encoding="utf-8") as f:
        pairs = json.load(f)
        
    scales = [0.5, 1.0]
    prompt_types = ["base", "detailed"]
    all_metrics = []
    
    for pair in pairs:
        pair_id = pair["id"]
        img_path = os.path.join("data/part3_data", pair["image"])
        base_prompt = pair["base_prompt"]
        detailed_prompt = pair["detailed_prompt"]
        
        print(f"Processing {pair_id}...")
        
        # Original image for viz
        orig_img = Image.open(img_path).convert("RGB").resize((512, 512))
        
        # Preprocessors
        canny_img = prepare_canny(img_path)
        hed_img = prepare_hed(img_path, hed_detector)
        
        # Ground truth edges for evaluation
        in_cv = cv2.cvtColor(np.array(orig_img), cv2.COLOR_RGB2GRAY)
        in_edge = cv2.Canny(in_cv, 100, 200)
        
        # Grid variables
        grid_imgs = [orig_img, canny_img, hed_img]
        grid_labels = ["Input", "Canny Cond", "HED Cond"]
        
        for scale in scales:
            for p_type in prompt_types:
                prompt = detailed_prompt if p_type == "detailed" else base_prompt
                
                set_global_seed(SEED)
                generator = torch.Generator(device=device).manual_seed(SEED)
                
                # Canny inference
                canny_out = canny_pipe(
                    prompt, image=canny_img, controlnet_conditioning_scale=scale,
                    num_inference_steps=20, generator=generator
                ).images[0]
                
                # SoftEdge inference
                hed_out = softedge_pipe(
                    prompt, image=hed_img, controlnet_conditioning_scale=scale,
                    num_inference_steps=20, generator=generator
                ).images[0]
                
                # Metrics for Canny
                c_clip = clip_scorer.score([canny_out], [prompt])[0].item()
                c_edge = edge_preservation(in_edge, canny_out)
                all_metrics.append({
                    "id": pair_id, "model": "Canny", "scale": scale, "prompt_type": p_type,
                    "clip_score": round(c_clip, 4), "edge_iou": round(c_edge["iou"], 4), "edge_f1": round(c_edge["f1"], 4)
                })
                
                # Metrics for HED
                h_clip = clip_scorer.score([hed_out], [prompt])[0].item()
                h_edge = edge_preservation(in_edge, hed_out)
                all_metrics.append({
                    "id": pair_id, "model": "HED", "scale": scale, "prompt_type": p_type,
                    "clip_score": round(h_clip, 4), "edge_iou": round(h_edge["iou"], 4), "edge_f1": round(h_edge["f1"], 4)
                })
                
                grid_imgs.extend([canny_out, hed_out])
                grid_labels.extend([f"Canny (S={scale}, {p_type})", f"HED (S={scale}, {p_type})"])
                
        # Save mega-grid (3 condition + 8 generated = 11 images -> 3 cols)
        save_path = os.path.join(out_dir, "comparisons", f"{pair_id}_grid.png")
        make_grid(grid_imgs, grid_labels, ncols=3, save_path=save_path)
        
    df = pd.DataFrame(all_metrics)
    df.to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
    
    # Summary
    print(df.groupby(['model', 'scale', 'prompt_type'])[['clip_score', 'edge_iou']].mean().reset_index())
    print("Part 3 finished.")

if __name__ == "__main__":
    main()
