import os
import cv2
import numpy as np
from pathlib import Path


ASSETS_DIR = Path(__file__).parent.parent.parent / "assets"

PREDEFINED_IMAGES = {
    name : name for name in os.listdir(ASSETS_DIR) if name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff"))
}


def get_image_names() -> list[str]:
    return list(PREDEFINED_IMAGES.keys())


def load_image(name: str) -> np.ndarray | None:
    filename = PREDEFINED_IMAGES.get(name)
    if not filename:
        return None
    path = ASSETS_DIR / filename
    if not path.exists():
        return None
    image = cv2.imread(str(path))
    return image


def load_image_from_path(path: str) -> np.ndarray | None:
    image = cv2.imread(path)
    return image
