import cv2
import numpy as np


def apply(image: np.ndarray, value: int) -> np.ndarray:
    """
    Binariza a imagem usando um limiar ajustável.
    value: 0-100 mapeado para 0-255
    """
    thresh = int(value * 2.55)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    _, binary = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
