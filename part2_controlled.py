import os
import json
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import torch
from utils.seed import set_global_seed
from utils.pipeline_factory import make_controlnet_pipeline
from utils.viz import make_grid, add_caption, save_with_metadata
from utils.metrics import CLIPScorer, edge_preservation

BASE_MODEL = "runwayml/stable-diffusion-v1-5"
CONTROLNET_ID = "lllyasviel/sd-controlnet-canny"
SEED = 42

def prepare_canny(image_path: str, low=100, high=200) -> Image.Image:
    image = cv2.imread(image_path)
    if image is None:
        print(f"Failed to read image at {image_path}")
        return None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (512, 512))
    
    edge = cv2.Canny(image, low, high)
    edge = np.stack([edge, edge, edge], axis=2)
    return Image.fromarray(edge)

def sweep_conditioning(pipe, image_path: str, prompt: str, scales: list[float], seed: int) -> dict:
    canny_img = prepare_canny(image_path)
    if canny_img is None:
        return None

    results = []
    base_img = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
    base_img = cv2.resize(base_img, (512, 512))
    base_pil = Image.fromarray(base_img)

    for scale in scales:
        set_global_seed(seed)
        generator = torch.Generator(device=pipe.device).manual_seed(seed)
        
        output = pipe(
            prompt,
            image=canny_img,
            controlnet_conditioning_scale=scale,
            num_inference_steps=30,
            generator=generator
        ).images[0]
        
        results.append({
            "scale": scale,
            "canny_img": canny_img,
            "output": output,
            "input_img": base_pil
        })
    return results

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = make_controlnet_pipeline(BASE_MODEL, CONTROLNET_ID, device=device)
    
    out_dir = "outputs/part2"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "comparisons"), exist_ok=True)
    
    clip_scorer = CLIPScorer(device=device)
    
    with open("data/part2_inputs/pairs.json", "r", encoding="utf-8") as f:
        pairs = json.load(f)
        
    scales = [0.2, 0.5, 0.8, 1.0, 1.3]
    all_metrics = []
    
    for pair in pairs:
        pair_id = pair["id"]
        img_path = os.path.join("data/part2_inputs", pair["image"])
        prompt = pair["prompt"]
        
        print(f"Processing {pair_id}...")
        results = sweep_conditioning(pipe, img_path, prompt, scales, SEED)
        if not results:
            print(f"Skipping {pair_id} due to processing error.")
            continue
            
        for res in results:
            scale = res["scale"]
            out_img = res["output"]
            input_pil = res["input_img"]
            canny_img = res["canny_img"]
            
            # metrics
            clip_score = clip_scorer.score([out_img], [prompt])[0].item()
            
            # extract edge maps for evaluation
            in_cv = cv2.cvtColor(np.array(input_pil), cv2.COLOR_RGB2GRAY)
            in_edge = cv2.Canny(in_cv, 100, 200)
            
            edge_metrics = edge_preservation(in_edge, out_img)
            
            metric_row = {
                "id": pair_id,
                "scale": scale,
                "clip_score": round(clip_score, 4),
                "edge_iou": round(edge_metrics["iou"], 4),
                "edge_f1": round(edge_metrics["f1"], 4)
            }
            all_metrics.append(metric_row)
            
            # save comparison
            grid_imgs = [input_pil, canny_img, out_img]
            grid_labels = ["Input", "Conditioning", f"Output (Scale={scale})"]
            
            save_path = os.path.join(out_dir, "comparisons", f"{pair_id}_scale{scale}.png")
            make_grid(grid_imgs, grid_labels, ncols=3, save_path=save_path)
            
    df = pd.DataFrame(all_metrics)
    df.to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
    
    # summarize
    print(df.groupby('scale')[['clip_score', 'edge_iou', 'edge_f1']].mean().reset_index().to_csv(index=False))
    
    import matplotlib.pyplot as plt
    summary_df = df.groupby('scale')[['clip_score', 'edge_iou']].mean().reset_index()
    plt.figure()
    plt.plot(summary_df['scale'], summary_df['clip_score'], label='CLIP Score', marker='o')
    plt.plot(summary_df['scale'], summary_df['edge_iou'], label='Edge IoU', marker='s')
    plt.xlabel("ControlNet Scale")
    plt.ylabel("Metric Value")
    plt.title("Strength Curve")
    plt.legend()
    plt.savefig(os.path.join(out_dir, "strength_curve.png"))
    
    print("Part 2 finished.")

if __name__ == "__main__":
    main()
