import matplotlib.pyplot as plt
import PIL.Image
import numpy as np
import math
from PIL import ImageDraw, PngImagePlugin

def make_grid(images: list[PIL.Image.Image], labels: list[str] = None, ncols: int = None, figsize: tuple = None, save_path: str = None):
    if not images:
        return
        
    if ncols is None:
        ncols = int(math.ceil(math.sqrt(len(images))))
    nrows = int(math.ceil(len(images) / ncols))
    
    if figsize is None:
        figsize = (ncols * 4, nrows * 4)
        
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    # Handle single image case
    if nrows == 1 and ncols == 1:
        axes = np.array([axes])
    axes = np.array(axes).flatten()
    
    for i, ax in enumerate(axes):
        if i < len(images):
            ax.imshow(images[i])
            if labels and i < len(labels):
                title = labels[i]
                if len(title) > 40:
                    title = title[:40] + "..."
                ax.set_title(title, fontsize=10)
            ax.axis('off')
        else:
            ax.axis('off')
            
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close(fig)

def add_caption(image: PIL.Image.Image, caption_dict: dict) -> PIL.Image.Image:
    """Embed config (model/scheduler/steps/cfg/seed/prompt) as image caption."""
    caption = " | ".join(f"{k}: {v}" for k, v in caption_dict.items())
    
    w, h = image.size
    new_h = h + 40
    new_img = PIL.Image.new("RGB", (w, new_h), color="white")
    new_img.paste(image, (0, 40))
    
    draw = ImageDraw.Draw(new_img)
    draw.text((10, 10), caption, fill="black")
    return new_img

def save_with_metadata(image: PIL.Image.Image, path: str, config: dict):
    """PNG metadata에 config 저장"""
    metadata = PngImagePlugin.PngInfo()
    for k, v in config.items():
        metadata.add_text(k, str(v))
    image.save(path, pnginfo=metadata)
