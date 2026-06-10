import cv2
import numpy as np


def apply(image: np.ndarray) -> np.ndarray:
    """Aplica filtro da Mediana para remoção de ruídos impulsivos."""
    return cv2.medianBlur(image, 5)
