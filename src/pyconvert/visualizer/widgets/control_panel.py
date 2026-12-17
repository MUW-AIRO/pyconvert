from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets
from PySide6.QtGui import QImage, QPixmap

from pyconvert.visualizer.geometry import display_roi_name


class ControlPanel(QtWidgets.QWidget):
    """Side-panel widget for controlling dose display settings and structure visibility."""

    doseVisibilityChanged = QtCore.Signal(bool)
    doseAlphaChanged = QtCore.Signal(float)
    doseThresholdChanged = QtCore.Signal(float)
    maskVisibilityChanged = QtCore.Signal(str, bool)

    def __init__(self, mask_names: list[str], max_dose: float, parent=None):
        super().__init__(parent)
        self._max_dose = max(1e-6, float(max_dose))
        layout = QtWidgets.QVBoxLayout(self)

        dose_group = QtWidgets.QGroupBox("Dose")
        dose_layout = QtWidgets.QFormLayout(dose_group)

        self.dose_checkbox = QtWidgets.QCheckBox("Show dose")
        self.dose_checkbox.setChecked(True)
        self.dose_checkbox.toggled.connect(self.doseVisibilityChanged.emit)

        self.alpha_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.alpha_slider.setRange(0, 100)
        self.alpha_slider.setValue(45)
        self.alpha_slider.valueChanged.connect(lambda v: self.doseAlphaChanged.emit(v / 100.0))

        self.threshold_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.threshold_slider.setRange(0, 100)
        self.threshold_slider.setValue(5)
        self.threshold_slider.valueChanged.connect(self._emit_threshold)
        self.threshold_value_label = QtWidgets.QLabel()

        self.dose_scale_label = QtWidgets.QLabel()
        self.colorbar_label = QtWidgets.QLabel()
        self.colorbar_label.setFixedSize(24, 180)
        self._update_colorbar()
        self._update_scale_label()
        self._update_threshold_label(0.05 * self._max_dose)

        dose_layout.addRow(self.dose_checkbox)
        dose_layout.addRow("Alpha", self.alpha_slider)
        dose_layout.addRow("Threshold", self.threshold_slider)
        dose_layout.addRow("Threshold Value", self.threshold_value_label)
        dose_layout.addRow("Dose Scale", self.dose_scale_label)
        dose_layout.addRow("Colorbar", self.colorbar_label)

        mask_group = QtWidgets.QGroupBox("Structures")
        mask_layout = QtWidgets.QVBoxLayout(mask_group)
        self.mask_checks: dict[str, QtWidgets.QCheckBox] = {}
        for name in sorted(mask_names):
            display = display_roi_name(name)
            cb = QtWidgets.QCheckBox(display)
            cb.setChecked(True)
            cb.toggled.connect(
                lambda checked, roi=name: self.maskVisibilityChanged.emit(roi, checked)
            )
            self.mask_checks[name] = cb
            mask_layout.addWidget(cb)

        layout.addWidget(dose_group)
        layout.addWidget(mask_group)
        layout.addStretch(1)

    def _emit_threshold(self, slider_value: int) -> None:
        threshold = (slider_value / 100.0) * self._max_dose
        self._update_threshold_label(threshold)
        self.doseThresholdChanged.emit(threshold)

    def _update_threshold_label(self, threshold: float) -> None:
        pct = 100.0 * threshold / self._max_dose if self._max_dose > 0 else 0.0
        self.threshold_value_label.setText(f"{threshold:.2f} Gy ({pct:.0f}%)")

    def _update_scale_label(self) -> None:
        self.dose_scale_label.setText(f"0.00 .. {self._max_dose:.2f} Gy")

    def _update_colorbar(self) -> None:
        h = self.colorbar_label.height()
        w = self.colorbar_label.width()
        lut = np.zeros((256, 3), dtype=np.uint8)
        x = np.linspace(0.0, 1.0, 256)
        # Blue -> Green -> Red ramp
        red = np.clip((x - 0.5) * 2.0, 0.0, 1.0)
        green = 1.0 - np.abs(2.0 * x - 1.0)
        blue = np.clip((0.5 - x) * 2.0, 0.0, 1.0)
        lut[:, 0] = (255 * red).astype(np.uint8)
        lut[:, 1] = (255 * green).astype(np.uint8)
        lut[:, 2] = (255 * blue).astype(np.uint8)

        grad = np.zeros((h, w, 3), dtype=np.uint8)
        for y in range(h):
            idx = 255 - int((y / max(1, h - 1)) * 255)
            grad[y, :, :] = lut[idx]

        img = QImage(grad.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self.colorbar_label.setPixmap(QPixmap.fromImage(img))

    def set_max_dose(self, max_dose: float) -> None:
        """Update the maximum dose value used to scale the threshold slider and colorbar label."""
        self._max_dose = max(1e-6, float(max_dose))
        self._update_scale_label()
        self._emit_threshold(self.threshold_slider.value())
