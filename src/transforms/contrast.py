import cv2
import numpy as np


def apply(image: np.ndarray, value: int) -> np.ndarray:
    """
    Ajusta o contraste da imagem.
    value: 0-100 mapeado para fator alpha 0.0 a 3.0 (50 = neutro)
    """
    alpha = value / 50.0 * 1.5  # 0.0 to 3.0, 50 -> 1.5
    if value == 50:
        alpha = 1.0
    return cv2.convertScaleAbs(image, alpha=alpha, beta=0)
