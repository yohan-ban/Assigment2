import os
import json
import torch
import pandas as pd
from utils.seed import set_global_seed
from utils.pipeline_factory import make_sd_pipeline
from utils.viz import make_grid, add_caption, save_with_metadata
from utils.metrics import CLIPScorer

MODEL_ID = "runwayml/stable-diffusion-v1-5"
SEED = 42

def load_prompts(path="data/prompts.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def run_experiment(pipe, prompts: list[str], steps: int, cfg: float, seed: int) -> list:
    set_global_seed(seed)
    generator = torch.Generator(device=pipe.device).manual_seed(seed)
    images = pipe(
        prompts, 
        num_inference_steps=steps, 
        guidance_scale=cfg, 
        generator=generator
    ).images
    return images

def save_results(images, configs, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for img, config in zip(images, configs):
        filename = f"{config['scheduler']}_steps{config['steps']}_cfg{config['cfg']}_{config['prompt_id']}.png"
        path = os.path.join(output_dir, filename)
        img_cap = add_caption(img, config)
        save_with_metadata(img_cap, path, config)

def main():
    prompts_data = load_prompts("data/prompts.json")
    prompt_texts = [p["prompt"] for p in prompts_data]
    prompt_ids = [p["id"] for p in prompts_data]
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_scorer = CLIPScorer(device=device)
    
    out_dir = "outputs/part1"
    os.makedirs(out_dir, exist_ok=True)
    
    all_metrics = []

    # Task 1.1: Scheduler Comparison
    schedulers = ["ddpm", "ddim", "euler", "dpm_multi"]
    scheduler_images = []
    scheduler_labels = []
    print("Starting Scheduler Sweep...")
    for sched in schedulers:
        pipe = make_sd_pipeline(MODEL_ID, sched, device=device)
        images = run_experiment(pipe, prompt_texts, steps=50, cfg=7.5, seed=SEED)
        
        scores = clip_scorer.score(images, prompt_texts)
        
        configs = []
        for i, (img, score) in enumerate(zip(images, scores.tolist())):
            cfg_dict = {
                "experiment": "scheduler_sweep",
                "scheduler": sched,
                "steps": 50,
                "cfg": 7.5,
                "seed": SEED,
                "prompt_id": prompt_ids[i],
                "clip_score": round(score, 4)
            }
            configs.append(cfg_dict)
            all_metrics.append(cfg_dict)
            scheduler_images.append(img)
            scheduler_labels.append(f"{sched} | {prompt_ids[i]}")
            
        save_results(images, configs, os.path.join(out_dir, "scheduler_sweep"))
        del pipe
        torch.cuda.empty_cache()
    
    make_grid(scheduler_images, scheduler_labels, ncols=5, save_path=os.path.join(out_dir, "scheduler_grid.png"))

    # Task 1.2: Step Count
    print("Starting Steps Sweep...")
    pipe = make_sd_pipeline(MODEL_ID, "dpm_multi", device=device)
    steps_list = [5, 10, 20, 30, 50, 100]
    steps_images = []
    steps_labels = []
    for steps in steps_list:
        images = run_experiment(pipe, prompt_texts, steps=steps, cfg=7.5, seed=SEED)
        scores = clip_scorer.score(images, prompt_texts)
        configs = []
        for i, (img, score) in enumerate(zip(images, scores.tolist())):
            cfg_dict = {
                "experiment": "steps_sweep",
                "scheduler": "dpm_multi",
                "steps": steps,
                "cfg": 7.5,
                "seed": SEED,
                "prompt_id": prompt_ids[i],
                "clip_score": round(score, 4)
            }
            configs.append(cfg_dict)
            all_metrics.append(cfg_dict)
            steps_images.append(img)
            steps_labels.append(f"steps: {steps} | {prompt_ids[i]}")
        save_results(images, configs, os.path.join(out_dir, "steps_sweep"))
        
    make_grid(steps_images, steps_labels, ncols=5, save_path=os.path.join(out_dir, "steps_grid.png"))

    # Task 1.3: CFG Sweep
    print("Starting CFG Sweep...")
    cfg_list = [1.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0]
    cfg_images = []
    cfg_labels = []
    for cfg in cfg_list:
        images = run_experiment(pipe, prompt_texts, steps=30, cfg=cfg, seed=SEED)
        scores = clip_scorer.score(images, prompt_texts)
        configs = []
        for i, (img, score) in enumerate(zip(images, scores.tolist())):
            cfg_dict = {
                "experiment": "cfg_sweep",
                "scheduler": "dpm_multi",
                "steps": 30,
                "cfg": cfg,
                "seed": SEED,
                "prompt_id": prompt_ids[i],
                "clip_score": round(score, 4)
            }
            configs.append(cfg_dict)
            all_metrics.append(cfg_dict)
            cfg_images.append(img)
            cfg_labels.append(f"cfg: {cfg} | {prompt_ids[i]}")
        save_results(images, configs, os.path.join(out_dir, "cfg_sweep"))
        
    make_grid(cfg_images, cfg_labels, ncols=5, save_path=os.path.join(out_dir, "cfg_grid.png"))
    
    # Save metrics
    print("Saving metrics...")
    df = pd.DataFrame(all_metrics)
    df.to_csv(os.path.join(out_dir, "clip_scores.csv"), index=False)
    
    summary = df.groupby(['experiment', 'scheduler', 'steps', 'cfg'])['clip_score'].agg(['mean', 'std']).reset_index()
    summary.to_csv(os.path.join(out_dir, "clip_scores_summary.csv"), index=False)
    print("Part 1 finished successfully.")

if __name__ == "__main__":
    main()
