import torch
import open_clip
from PIL import Image
import numpy as np
import cv2

class CLIPScorer:
    """ViT-B/32 OpenAI weights. 배치 처리 지원."""
    def __init__(self, model_name="ViT-B-32", pretrained="openai", device="cuda"):
        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model = self.model.to(device)
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

    @torch.no_grad()
    def score(self, images: list[Image.Image], prompts: list[str]) -> torch.Tensor:
        image_inputs = torch.stack([self.preprocess(img) for img in images]).to(self.device)
        text_inputs = self.tokenizer(prompts).to(self.device)
        
        image_features = self.model.encode_image(image_inputs)
        text_features = self.model.encode_text(text_inputs)
        
        image_features /= image_features.norm(dim=-1, keepdim=True)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        
        similarity = (100.0 * image_features * text_features).sum(dim=-1)
        return similarity

def edge_preservation(input_edge: np.ndarray, output_image: Image.Image, low=100, high=200) -> dict:
    """returns {'iou': ..., 'f1': ..., 'precision': ..., 'recall': ...}"""
    if isinstance(output_image, Image.Image):
        out_cv = np.array(output_image)
        out_cv = cv2.cvtColor(out_cv, cv2.COLOR_RGB2GRAY)
    else:
        out_cv = output_image
        
    out_edge = cv2.Canny(out_cv, low, high)
    
    e_in = (input_edge > 127).astype(np.float32)
    e_out = (out_edge > 127).astype(np.float32)
    
    intersection = (e_in * e_out).sum()
    union = e_in.sum() + e_out.sum() - intersection
    
    iou = intersection / (union + 1e-8)
    precision = intersection / (e_out.sum() + 1e-8)
    recall = intersection / (e_in.sum() + 1e-8)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    
    return {'iou': float(iou), 'f1': float(f1), 'precision': float(precision), 'recall': float(recall)}

def compute_fid(real_dir: str, fake_dir: str) -> float:
    """clean-fid 래퍼"""
    from cleanfid import fid
    score = fid.compute_fid(real_dir, fake_dir)
    return float(score)

def lpips_score(img_a, img_b) -> float:
    # requires lpips library
    import lpips
    import torchvision.transforms as transforms
    
    loss_fn = lpips.LPIPS(net='alex')
    transform = transforms.ToTensor()
    
    a_t = transform(img_a).unsqueeze(0) * 2 - 1
    b_t = transform(img_b).unsqueeze(0) * 2 - 1
    
    dist = loss_fn(a_t, b_t)
    return float(dist.item())
