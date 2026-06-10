import cv2
import numpy as np


def apply(image: np.ndarray) -> np.ndarray:
    """Aplica filtro Gaussiano para suavização da imagem."""
    return cv2.GaussianBlur(image, (5, 5), sigmaX=0)
