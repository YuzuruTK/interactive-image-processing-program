import numpy as np


def apply(image: np.ndarray) -> np.ndarray:
    """Gera o negativo da imagem."""
    return 255 - image
