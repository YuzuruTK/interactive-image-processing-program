import cv2
import numpy as np


def apply(image: np.ndarray) -> np.ndarray:
    """Aplica filtro Sobel para detecção de bordas horizontais e verticais."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(sobel_x, sobel_y)
    result = cv2.convertScaleAbs(magnitude)
    return cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
