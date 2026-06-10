import cv2
import numpy as np
from pathlib import Path


SUPPORTED_FORMATS = {
    "PNG (*.png)": ".png",
    "JPEG (*.jpg *.jpeg)": ".jpg",
    "BMP (*.bmp)": ".bmp",
}


def save_image(image: np.ndarray, path: str) -> bool:
    """
    Salva a imagem no caminho especificado.
    Retorna True em caso de sucesso, False caso contrário.
    """
    try:
        ext = Path(path).suffix.lower()
        if ext not in [".png", ".jpg", ".jpeg", ".bmp"]:
            path = path + ".png"
        result = cv2.imwrite(path, image)
        return result
    except Exception:
        return False
