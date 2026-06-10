import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont, QColor, QPalette
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QSlider, QComboBox,
    QGroupBox, QFileDialog, QSizePolicy, QScrollArea,
    QFrame, QStatusBar, QGridLayout
)

from ui.widgets import ImageViewer
from services import image_loader, image_saver
from filters import gaussian, median, laplacian, sobel
from transforms import brightness, contrast, threshold, grayscale, invert, isolate_color


# ──────────────────────────── Palette ────────────────────────────
BG_DARK    = "#0d0d1a"
BG_PANEL   = "#13132b"
BG_CARD    = "#1a1a35"
ACCENT     = "#7c4dff"
ACCENT2    = "#00e5ff"
TEXT_MAIN  = "#e8e8ff"
TEXT_DIM   = "#6a6a9a"
BORDER     = "#2a2a4a"
SUCCESS    = "#00c896"
WARNING    = "#ff6b35"


BUTTON_BASE = f"""
    QPushButton {{
        background-color: {BG_CARD};
        color: {TEXT_MAIN};
        border: 1px solid {BORDER};
        border-radius: 6px;
        padding: 7px 14px;
        font-size: 12px;
        font-weight: 500;
    }}
    QPushButton:hover {{
        background-color: #25254a;
        border-color: {ACCENT};
        color: #ffffff;
    }}
    QPushButton:pressed {{
        background-color: {ACCENT};
        border-color: {ACCENT};
    }}
    QPushButton:checked {{
        background-color: {ACCENT};
        border-color: {ACCENT};
        color: #ffffff;
    }}
"""

BUTTON_ACCENT = f"""
    QPushButton {{
        background-color: {ACCENT};
        color: #ffffff;
        border: none;
        border-radius: 6px;
        padding: 9px 20px;
        font-size: 13px;
        font-weight: 600;
    }}
    QPushButton:hover {{
        background-color: #9c6dff;
    }}
    QPushButton:pressed {{
        background-color: #5c2ddf;
    }}
"""

BUTTON_SUCCESS = f"""
    QPushButton {{
        background-color: {SUCCESS};
        color: #001a12;
        border: none;
        border-radius: 6px;
        padding: 9px 20px;
        font-size: 13px;
        font-weight: 700;
    }}
    QPushButton:hover {{
        background-color: #00e0aa;
    }}
    QPushButton:pressed {{
        background-color: #009966;
    }}
"""

SLIDER_STYLE = f"""
    QSlider::groove:horizontal {{
        height: 4px;
        background: {BORDER};
        border-radius: 2px;
    }}
    QSlider::handle:horizontal {{
        background: {ACCENT};
        border: 2px solid #ffffff;
        width: 14px;
        height: 14px;
        margin: -5px 0;
        border-radius: 7px;
    }}
    QSlider::sub-page:horizontal {{
        background: {ACCENT};
        border-radius: 2px;
    }}
    QSlider::handle:horizontal:hover {{
        background: {ACCENT2};
    }}
"""

COMBO_STYLE = f"""
    QComboBox {{
        background-color: {BG_CARD};
        color: {TEXT_MAIN};
        border: 1px solid {BORDER};
        border-radius: 6px;
        padding: 6px 10px;
        font-size: 12px;
        min-width: 180px;
    }}
    QComboBox:hover {{
        border-color: {ACCENT};
    }}
    QComboBox::drop-down {{
        border: none;
        padding-right: 8px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {BG_CARD};
        color: {TEXT_MAIN};
        border: 1px solid {BORDER};
        selection-background-color: {ACCENT};
    }}
"""

GROUP_STYLE = f"""
    QGroupBox {{
        color: {TEXT_DIM};
        border: 1px solid {BORDER};
        border-radius: 8px;
        margin-top: 12px;
        padding-top: 8px;
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 1px;
        text-transform: uppercase;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        padding: 0 8px;
        left: 12px;
    }}
"""


def make_label(text: str, dim: bool = False, size: int = 12) -> QLabel:
    lbl = QLabel(text)
    color = TEXT_DIM if dim else TEXT_MAIN
    lbl.setStyleSheet(f"color: {color}; font-size: {size}px; background: transparent;")
    return lbl


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Processamento Digital de Imagens")
        self.setMinimumSize(1100, 720)

        self._original_image: np.ndarray | None = None
        self._processed_image: np.ndarray | None = None

        # Active states
        self._active_filter: str | None = None
        self._active_toggles: set[str] = set()

        self._pending_update = False
        self._timer = QTimer()
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._apply_pipeline)

        self._build_ui()
        self._apply_global_style()

        # Load first image by default
        self._on_image_selected(self._combo_image.currentText())

    # ─────────────────────────────── UI Build ───────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 16, 16, 12)
        root.setSpacing(12)

        # ── Header ──
        header = QHBoxLayout()
        title = make_label("PDI Studio", size=20)
        title.setStyleSheet(f"color: {TEXT_MAIN}; font-size: 20px; font-weight: 700; background: transparent;")
        subtitle = make_label("Processamento Digital de Imagens", dim=True)
        header.addWidget(title)
        header.addWidget(subtitle)
        header.addStretch()

        # Image selector
        header.addWidget(make_label("Imagem:", dim=True))
        self._combo_image = QComboBox()
        self._combo_image.setStyleSheet(COMBO_STYLE)
        for name in image_loader.get_image_names():
            self._combo_image.addItem(name)
        self._combo_image.currentTextChanged.connect(self._on_image_selected)
        header.addWidget(self._combo_image)
        root.addLayout(header)

        # ── Image viewers ──
        viewers_layout = QHBoxLayout()
        viewers_layout.setSpacing(12)

        orig_group = QGroupBox("ORIGINAL")
        orig_group.setStyleSheet(GROUP_STYLE)
        orig_layout = QVBoxLayout(orig_group)
        orig_layout.setContentsMargins(8, 8, 8, 8)
        self._viewer_original = ImageViewer("Selecione uma imagem")
        orig_layout.addWidget(self._viewer_original)

        mod_group = QGroupBox("RESULTADO")
        mod_group.setStyleSheet(GROUP_STYLE)
        mod_layout = QVBoxLayout(mod_group)
        mod_layout.setContentsMargins(8, 8, 8, 8)
        self._viewer_modified = ImageViewer("Aguardando processamento...")
        mod_layout.addWidget(self._viewer_modified)

        viewers_layout.addWidget(orig_group, 1)
        viewers_layout.addWidget(mod_group, 1)
        root.addLayout(viewers_layout, stretch=3)

        # ── Controls ──
        controls_scroll = QScrollArea()
        controls_scroll.setWidgetResizable(True)
        controls_scroll.setFrameShape(QFrame.Shape.NoFrame)
        controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        controls_scroll.setStyleSheet(f"background: transparent;")
        controls_scroll.setMaximumHeight(280)

        controls_widget = QWidget()
        controls_widget.setStyleSheet(f"background: transparent;")
        controls_main = QVBoxLayout(controls_widget)
        controls_main.setContentsMargins(0, 0, 0, 0)
        controls_main.setSpacing(10)

        # ── Filters ──
        filter_group = QGroupBox("FILTROS")
        filter_group.setStyleSheet(GROUP_STYLE)
        filter_layout = QHBoxLayout(filter_group)
        filter_layout.setContentsMargins(12, 16, 12, 12)
        filter_layout.setSpacing(8)

        self._filter_buttons: dict[str, QPushButton] = {}
        filters = [
            ("Gaussiano", "gaussian"),
            ("Mediana", "median"),
            ("Laplaciano", "laplacian"),
            ("Sobel", "sobel"),
        ]
        for label, key in filters:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setStyleSheet(BUTTON_BASE)
            btn.clicked.connect(lambda checked, k=key: self._on_filter_clicked(k))
            self._filter_buttons[key] = btn
            filter_layout.addWidget(btn)

        btn_reset_filters = QPushButton("✕  Limpar Filtro")
        btn_reset_filters.setStyleSheet(BUTTON_BASE)
        btn_reset_filters.clicked.connect(self._reset_filter)
        filter_layout.addStretch()
        filter_layout.addWidget(btn_reset_filters)

        controls_main.addWidget(filter_group)

        # ── Transforms: sliders ──
        transform_group = QGroupBox("TRANSFORMAÇÕES")
        transform_group.setStyleSheet(GROUP_STYLE)
        transform_layout = QGridLayout(transform_group)
        transform_layout.setContentsMargins(12, 16, 12, 12)
        transform_layout.setHorizontalSpacing(16)
        transform_layout.setVerticalSpacing(8)

        # Sliders
        self._sliders: dict[str, QSlider] = {}
        self._slider_labels: dict[str, QLabel] = {}
        slider_defs = [
            ("brightness", "Brilho", 50),
            ("contrast", "Contraste", 50),
            ("threshold", "Binarização", 50),
        ]

        for col, (key, label_text, default) in enumerate(slider_defs):
            lbl = make_label(label_text, dim=True, size=11)
            lbl.setStyleSheet(f"color: {TEXT_DIM}; font-size: 11px; font-weight: 600; letter-spacing: 0.5px; background: transparent;")
            transform_layout.addWidget(lbl, 0, col * 2)

            val_lbl = make_label(str(default), size=11)
            val_lbl.setStyleSheet(f"color: {ACCENT2}; font-size: 11px; font-weight: 600; background: transparent; min-width: 24px;")
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            transform_layout.addWidget(val_lbl, 0, col * 2 + 1)

            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(default)
            slider.setStyleSheet(SLIDER_STYLE)
            slider.valueChanged.connect(lambda v, k=key, vl=val_lbl: (vl.setText(str(v)), self._schedule_update()))
            self._sliders[key] = slider
            self._slider_labels[key] = val_lbl
            transform_layout.addWidget(slider, 1, col * 2, 1, 2)

        # Toggle buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self._toggle_buttons: dict[str, QPushButton] = {}
        toggles = [
            ("grayscale", "Tons de Cinza"),
            ("invert",    "Inverter Cores"),
        ]
        for key, label_text in toggles:
            btn = QPushButton(label_text)
            btn.setCheckable(True)
            btn.setStyleSheet(BUTTON_BASE)
            btn.clicked.connect(lambda checked, k=key: self._on_toggle_clicked(k))
            self._toggle_buttons[key] = btn
            btn_row.addWidget(btn)

        # Isolate color
        btn_row.addWidget(make_label("Isolar:", dim=True))
        self._combo_color = QComboBox()
        self._combo_color.setStyleSheet(COMBO_STYLE)
        self._combo_color.setMinimumWidth(130)
        for c in isolate_color.COLOR_NAMES:
            self._combo_color.addItem(c)
        self._combo_color.currentTextChanged.connect(lambda _: self._schedule_update() if "isolate" in self._active_toggles else None)
        btn_row.addWidget(self._combo_color)

        btn_isolate = QPushButton("Isolar Cor")
        btn_isolate.setCheckable(True)
        btn_isolate.setStyleSheet(BUTTON_BASE)
        btn_isolate.clicked.connect(lambda: self._on_toggle_clicked("isolate"))
        self._toggle_buttons["isolate"] = btn_isolate
        btn_row.addWidget(btn_isolate)

        btn_row.addStretch()

        btn_reset_all = QPushButton("↺  Resetar Tudo")
        btn_reset_all.setStyleSheet(BUTTON_BASE)
        btn_reset_all.clicked.connect(self._reset_all)
        btn_row.addWidget(btn_reset_all)

        transform_layout.addLayout(btn_row, 2, 0, 1, 6)
        controls_main.addWidget(transform_group)

        controls_scroll.setWidget(controls_widget)
        root.addWidget(controls_scroll, stretch=0)

        # ── Bottom bar: save ──
        bottom = QHBoxLayout()
        self._status_label = make_label("Pronto.", dim=True)
        bottom.addWidget(self._status_label)
        bottom.addStretch()

        btn_save = QPushButton("⬇  Salvar Imagem")
        btn_save.setStyleSheet(BUTTON_SUCCESS)
        btn_save.clicked.connect(self._save_image)
        bottom.addWidget(btn_save)
        root.addLayout(bottom)

    def _apply_global_style(self):
        self.setStyleSheet(f"""
            QMainWindow, QWidget {{
                background-color: {BG_DARK};
                color: {TEXT_MAIN};
                font-family: 'Inter', 'Segoe UI', 'Ubuntu', sans-serif;
            }}
            QScrollBar:vertical {{
                background: {BG_PANEL};
                width: 6px;
                border-radius: 3px;
            }}
            QScrollBar::handle:vertical {{
                background: {BORDER};
                border-radius: 3px;
            }}
            QScrollBar:horizontal {{
                height: 6px;
                background: {BG_PANEL};
            }}
            QScrollBar::handle:horizontal {{
                background: {BORDER};
                border-radius: 3px;
            }}
        """)

    # ─────────────────────────────── Event handlers ───────────────────────────────

    def _on_image_selected(self, name: str):
        image = image_loader.load_image(name)
        if image is not None:
            self._original_image = image
            self._viewer_original.set_image(image)
            self._schedule_update()
            self._set_status(f"Imagem carregada: {name}")
        else:
            self._set_status("Erro ao carregar imagem.", error=True)

    def _on_filter_clicked(self, key: str):
        # Exclusive filter selection
        for k, btn in self._filter_buttons.items():
            if k != key:
                btn.setChecked(False)
        if self._filter_buttons[key].isChecked():
            self._active_filter = key
        else:
            self._active_filter = None
        self._schedule_update()

    def _on_toggle_clicked(self, key: str):
        if self._toggle_buttons[key].isChecked():
            self._active_toggles.add(key)
        else:
            self._active_toggles.discard(key)
        self._schedule_update()

    def _reset_filter(self):
        self._active_filter = None
        for btn in self._filter_buttons.values():
            btn.setChecked(False)
        self._schedule_update()

    def _reset_all(self):
        self._active_filter = None
        self._active_toggles.clear()
        for btn in self._filter_buttons.values():
            btn.setChecked(False)
        for btn in self._toggle_buttons.values():
            btn.setChecked(False)
        for key, slider in self._sliders.items():
            slider.blockSignals(True)
            slider.setValue(50)
            slider.blockSignals(False)
            self._slider_labels[key].setText("50")
        self._schedule_update()
        self._set_status("Configurações resetadas.")

    def _schedule_update(self):
        self._timer.start(80)  # debounce 80ms

    # ─────────────────────────────── Pipeline ───────────────────────────────

    def _apply_pipeline(self):
        if self._original_image is None:
            return

        img = self._original_image.copy()

        # 1. Apply filter (exclusive)
        if self._active_filter == "gaussian":
            img = gaussian.apply(img)
        elif self._active_filter == "median":
            img = median.apply(img)
        elif self._active_filter == "laplacian":
            img = laplacian.apply(img)
        elif self._active_filter == "sobel":
            img = sobel.apply(img)

        # 2. Slider transforms
        bv = self._sliders["brightness"].value()
        cv = self._sliders["contrast"].value()
        tv = self._sliders["threshold"].value()

        if bv != 50:
            img = brightness.apply(img, bv)
        if cv != 50:
            img = contrast.apply(img, cv)

        # 3. Toggle transforms
        if "grayscale" in self._active_toggles:
            img = grayscale.apply(img)

        if "invert" in self._active_toggles:
            img = invert.apply(img)

        if "isolate" in self._active_toggles:
            color = self._combo_color.currentText()
            img = isolate_color.apply(img, color)

        # 4. Binarization (applied last among transforms)
        if tv != 50:
            img = threshold.apply(img, tv)

        self._processed_image = img
        self._viewer_modified.set_image(img)

    # ─────────────────────────────── Save ───────────────────────────────

    def _save_image(self):
        if self._processed_image is None:
            self._set_status("Nenhuma imagem processada para salvar.", error=True)
            return

        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Salvar Imagem",
            "imagem_processada.png",
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;BMP (*.bmp)",
        )
        if path:
            ok = image_saver.save_image(self._processed_image, path)
            if ok:
                self._set_status(f"Imagem salva em: {path}")
            else:
                self._set_status("Erro ao salvar imagem.", error=True)

    def _set_status(self, msg: str, error: bool = False):
        color = WARNING if error else TEXT_DIM
        self._status_label.setStyleSheet(f"color: {color}; font-size: 11px; background: transparent;")
        self._status_label.setText(msg)
