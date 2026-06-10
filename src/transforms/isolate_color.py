import cv2
import numpy as np

# Ranges in HSV for common colors
COLOR_RANGES = {
    "Vermelho": [(0, 80, 40), (10, 255, 255), (160, 80, 40), (180, 255, 255)],
    "Verde":    [(40, 60, 40), (90, 255, 255)],
    "Azul":     [(100, 60, 40), (140, 255, 255)],
    "Amarelo":  [(20, 80, 80), (35, 255, 255)],
    "Ciano":    [(80, 60, 40), (100, 255, 255)],
    "Magenta":  [(140, 60, 40), (165, 255, 255)],
    "Laranja":  [(10, 80, 60), (22, 255, 255)],
}

COLOR_NAMES = list(COLOR_RANGES.keys())


def apply(image: np.ndarray, color_name: str) -> np.ndarray:
    """
    Preserva a cor selecionada e converte o restante para escala de cinza.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    ranges = COLOR_RANGES.get(color_name, COLOR_RANGES["Vermelho"])

    if len(ranges) == 4:
        lower1 = np.array(ranges[0])
        upper1 = np.array(ranges[1])
        lower2 = np.array(ranges[2])
        upper2 = np.array(ranges[3])
        mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)
    else:
        lower = np.array(ranges[0])
        upper = np.array(ranges[1])
        mask = cv2.inRange(hsv, lower, upper)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    result = np.where(mask[:, :, np.newaxis] > 0, image, gray_bgr)
    return result.astype(np.uint8)
