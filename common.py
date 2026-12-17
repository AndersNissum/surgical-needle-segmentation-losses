from pathlib import Path

import numpy as np
from PIL import Image

DATA_DIR = Path.home() / "data" / "surgical-seg"
SPLITS = ["Train", "Validation", "Test"]
CLASSES = ["Background", "Tool shaft", "Needle", "Suture pad", "Tool end-effector", "Insertion points"]
COLOURS = np.array(
    [[0, 0, 0], [0, 0, 255], [255, 0, 0], [0, 255, 0], [250, 250, 55], [42, 125, 209]],
    dtype=np.uint8,
)


def image_paths(split):
    return sorted((DATA_DIR / "Images" / split).glob("*.png"))


def load_image(path):
    return np.array(Image.open(path).convert("RGB"))


def load_mask(image_path):
    rgb = np.array(Image.open(DATA_DIR / "Labels" / image_path.parent.name / image_path.name).convert("RGB"))
    mask = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    for index, colour in enumerate(COLOURS):
        mask[(rgb == colour).all(axis=-1)] = index
    if (mask == 255).any():
        raise ValueError(f"Unknown colour in the mask of {image_path.name}")
    return mask
