import cv2
import numpy as np
from PIL import Image as PILImage
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QImage, QPixmap, QPainter, QColor, QFont
from PySide6.QtWidgets import QLabel, QSizePolicy, QFrame


def numpy_to_pixmap(image: np.ndarray) -> QPixmap:
    """Converte array NumPy (BGR) para QPixmap."""
    if image is None:
        return QPixmap()

    if len(image.shape) == 2:
        # Grayscale
        h, w = image.shape
        qimg = QImage(image.data, w, h, w, QImage.Format.Format_Grayscale8)
    else:
        # BGR -> RGB
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb.data.tobytes(), w, h, bytes_per_line, QImage.Format.Format_RGB888)

    return QPixmap.fromImage(qimg)


class ImageViewer(QLabel):
    """Label que exibe uma imagem redimensionada mantendo proporção."""

    def __init__(self, placeholder: str = "", parent=None):
        super().__init__(parent)
        self._placeholder = placeholder
        self._pixmap_original: QPixmap | None = None

        self.setMinimumSize(200, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("""
            ImageViewer {
                background-color: #1a1a2e;
                border: 1px solid #2d2d4e;
                border-radius: 6px;
                color: #5a5a8a;
                font-size: 13px;
            }
        """)
        self.setText(self._placeholder)

    def set_image(self, image: np.ndarray | None):
        if image is None:
            self._pixmap_original = None
            self.setText(self._placeholder)
            return
        self._pixmap_original = numpy_to_pixmap(image)
        self._update_display()

    def _update_display(self):
        if self._pixmap_original and not self._pixmap_original.isNull():
            scaled = self._pixmap_original.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.setPixmap(scaled)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_display()
