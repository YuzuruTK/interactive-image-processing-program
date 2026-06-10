import cv2
import numpy as np


def apply(image: np.ndarray, value: int) -> np.ndarray:
    """
    Ajusta o brilho da imagem.
    value: 0-100 mapeado para -127 a +127
    """
    beta = int((value - 50) * 2.54)  # -127 to +127
    return cv2.convertScaleAbs(image, alpha=1.0, beta=beta)
