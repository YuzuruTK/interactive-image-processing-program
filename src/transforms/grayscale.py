import cv2
import numpy as np


def apply(image: np.ndarray) -> np.ndarray:
    """Converte a imagem para tons de cinza."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
