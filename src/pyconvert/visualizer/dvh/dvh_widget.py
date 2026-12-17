from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from pyconvert.visualizer.geometry import cumulative_dvh, display_roi_name
from pyconvert.visualizer.models import Volume3D


class DVHWidget(QtWidgets.QWidget):
    """Display Dose-Volume Histogram for selected ROIs."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("DVH")

        vbox = QtWidgets.QVBoxLayout(self)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(2)

        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Dose (Gy)")
        self.plot.setLabel("left", "Volume (%)")
        self.plot.setTitle("Dose Volume Histogram")
        self.plot.setYRange(0, 100)
        vbox.addWidget(self.plot, stretch=1)

        # Legend bar below the plot – wrapping flow of chip widgets
        legend_bar = QtWidgets.QWidget()
        legend_bar.setMaximumHeight(72)
        self._legend_layout = QtWidgets.QHBoxLayout(legend_bar)
        self._legend_layout.setContentsMargins(6, 2, 6, 2)
        self._legend_layout.setSpacing(12)
        self._legend_layout.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter
        )
        vbox.addWidget(legend_bar, stretch=0)

        self._legend_bar = legend_bar

        self._dose: Volume3D | None = None
        self._compare_dose: Volume3D | None = None
        self._primary_plan_label: str = "Selected"
        self._compare_plan_label: str = "Compare"
        self._masks: dict[str, Volume3D] = {}
        # Per-structure caches so toggling only redraws: voxel indices of each mask, and the
        # sorted dose values of each (structure, dose volume) pair.
        self._mask_index_cache: dict[str, np.ndarray] = {}
        self._sorted_dose_cache: dict[tuple[str, int], np.ndarray] = {}
        self._mask_colors: dict[str, tuple[int, int, int]] = {}
        self._dose_normalization = 1.0

    def set_data(
        self,
        dose: Volume3D | None,
        masks: dict[str, Volume3D],
        mask_colors: dict[str, tuple[int, int, int]],
    ) -> None:
        """Set dose volume and ROI masks."""
        self._dose = dose
        self._masks = masks
        self._mask_index_cache.clear()
        self._sorted_dose_cache.clear()
        self._mask_colors = mask_colors
        self.update_dvh()

    def set_dose(self, dose: Volume3D | None) -> None:
        """Update the active dose volume without changing masks."""
        self._dose = dose

    def set_compare_dose(self, dose: Volume3D | None) -> None:
        """Update optional compare-plan dose volume."""
        self._compare_dose = dose

    def set_plan_labels(self, primary_label: str, compare_label: str | None = None) -> None:
        """Set labels used in the DVH line-style hint."""
        self._primary_plan_label = primary_label or "Selected"
        if compare_label is not None:
            self._compare_plan_label = compare_label or "Compare"

    def _mask_indices(self, roi_name: str, mask: Volume3D) -> np.ndarray:
        """Flat voxel indices of a mask (computed once per structure)."""
        cached = self._mask_index_cache.get(roi_name)
        if cached is None:
            cached = np.flatnonzero(np.asarray(mask.data) > 0)
            self._mask_index_cache[roi_name] = cached
        return cached

    def _sorted_doses(
        self, roi_name: str, indices: np.ndarray, volume: Volume3D, data: np.ndarray
    ) -> np.ndarray:
        """Sorted dose values inside a structure (computed once per structure and dose)."""
        key = (roi_name, id(volume.data))
        cached = self._sorted_dose_cache.get(key)
        if cached is None:
            cached = np.sort(data.reshape(-1)[indices])
            self._sorted_dose_cache[key] = cached
        return cached

    def update_dvh(
        self,
        visible_masks: set[str] | None = None,
        dose_max: float | None = None,
    ) -> None:
        """Compute and display DVH for visible masks."""
        self.plot.clear()

        # Clear legend bar
        while self._legend_layout.count():
            item = self._legend_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not self._masks:
            return

        if self._dose is None and self._compare_dose is None:
            return

        visible = visible_masks or set(self._masks.keys())
        primary_data = (
            np.asarray(self._dose.data, dtype=np.float32) if self._dose is not None else None
        )
        compare_data = (
            np.asarray(self._compare_dose.data, dtype=np.float32)
            if self._compare_dose is not None
            else None
        )
        # Always use the larger of the passed hint and the actual data max so
        # the axis never cuts off real dose values.
        primary_max = float(primary_data.max()) if primary_data is not None else 0.0
        compare_max = float(compare_data.max()) if compare_data is not None else 0.0
        data_max = max(primary_max, compare_max)
        dose_max_val = max(data_max, dose_max) if dose_max is not None else data_max

        if dose_max_val <= 0:
            dose_max_val = 1.0

        # Add 1% margin to max dose for axis display
        dose_max_display = dose_max_val * 1.01
        dose_bins = np.linspace(0, dose_max_display, 256)

        for roi_name, mask in self._masks.items():
            if roi_name not in visible:
                continue

            indices = self._mask_indices(roi_name, mask)
            if indices.size == 0:
                continue

            display_name = display_roi_name(roi_name)

            color = self._mask_colors.get(roi_name, (0, 255, 0))
            if primary_data is not None:
                assert self._dose is not None
                dvh = cumulative_dvh(
                    self._sorted_doses(roi_name, indices, self._dose, primary_data), dose_bins
                )
                pen = pg.mkPen(color=color, width=2)
                self.plot.plot(dose_bins, dvh, pen=pen)

            if compare_data is not None:
                assert self._compare_dose is not None
                dvh_compare = cumulative_dvh(
                    self._sorted_doses(roi_name, indices, self._compare_dose, compare_data),
                    dose_bins,
                )
                pen_compare = pg.mkPen(color=color, width=2, style=QtCore.Qt.PenStyle.DashLine)
                self.plot.plot(dose_bins, dvh_compare, pen=pen_compare)

            # Add chip to bottom legend bar: coloured square + label
            chip = QtWidgets.QWidget()
            chip_layout = QtWidgets.QHBoxLayout(chip)
            chip_layout.setContentsMargins(0, 0, 0, 0)
            chip_layout.setSpacing(5)

            r, g, b = color[0], color[1], color[2]
            swatch = QtWidgets.QLabel()
            swatch.setFixedSize(14, 14)
            swatch.setStyleSheet(
                f"background-color: rgb({r},{g},{b}); border-radius: 2px; border: none;"
            )
            chip_layout.addWidget(swatch)

            lbl = QtWidgets.QLabel(display_name)
            lbl.setStyleSheet("font-size: 9pt; color: white;")
            chip_layout.addWidget(lbl)

            self._legend_layout.addWidget(chip)

        if compare_data is not None:
            hint = QtWidgets.QLabel(
                f"Solid: {self._primary_plan_label}    Dashed: {self._compare_plan_label}"
            )
            hint.setStyleSheet("font-size: 8pt; color: #bbbbbb;")
            self._legend_layout.addWidget(hint)
