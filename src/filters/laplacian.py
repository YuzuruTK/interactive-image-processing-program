import cv2
import numpy as np


def apply(image: np.ndarray) -> np.ndarray:
    """Aplica filtro Laplaciano para realce de bordas."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    lap_abs = cv2.convertScaleAbs(lap)
    return cv2.cvtColor(lap_abs, cv2.COLOR_GRAY2BGR)
