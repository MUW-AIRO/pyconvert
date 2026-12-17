"""Tri-planar MPR (multi-planar reconstruction) view widget for the visualiser.

Excluded from mypy checking (see ``pyproject.toml``).
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from pyconvert.visualizer.geometry import extract_contours, extract_slice
from pyconvert.visualizer.models import DoseVolume, ViewerState, Volume3D


class _SlicePlot(pg.PlotWidget):
    sliceScrolled = QtCore.Signal(int)

    def wheelEvent(self, event):
        """Translate mouse wheel rotation into slice scroll signals."""
        delta = event.angleDelta().y()
        if delta > 0:
            self.sliceScrolled.emit(+1)
        elif delta < 0:
            self.sliceScrolled.emit(-1)
        super().wheelEvent(event)


class _PlaneWidget(QtWidgets.QWidget):
    indexChanged = QtCore.Signal(int)

    def __init__(self, plane: str, axis: int, parent=None):
        super().__init__(parent)
        self.plane = plane
        self.axis = axis

        layout = QtWidgets.QVBoxLayout(self)
        self.title = QtWidgets.QLabel(plane.capitalize())
        self.title.setStyleSheet("font-weight: bold;")
        layout.addWidget(self.title)

        self.plot = _SlicePlot()
        self.plot.setMenuEnabled(False)
        self.plot.hideAxis("left")
        self.plot.hideAxis("bottom")
        self.plot.setAspectLocked(True)
        if self.plane == "axial":
            # Radiology-style upside-down axial presentation.
            self.plot.getViewBox().invertY(True)
        self.plot.sliceScrolled.connect(self._on_scroll)

        # Use explicit row-major image coordinates so contour x/y points match
        # the displayed CT and dose slices. pyqtgraph defaults to col-major.
        self.base_item = pg.ImageItem(axisOrder="row-major")
        self.dose_item = pg.ImageItem(axisOrder="row-major")
        self.plot.addItem(self.base_item)
        self.plot.addItem(self.dose_item)

        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self.indexChanged.emit)

        layout.addWidget(self.plot, stretch=1)
        layout.addWidget(self.slider)

        self._contour_items: list[pg.PlotDataItem] = []
        self._view_size_mm: tuple[float, float] | None = None

    def set_view_rect(self, width_mm: float, height_mm: float) -> None:
        """Set the physical extent of the view in millimetres; no-ops when unchanged."""
        size = (float(width_mm), float(height_mm))
        if self._view_size_mm == size:
            return
        self._view_size_mm = size
        self.plot.setXRange(0.0, width_mm, padding=0.0)
        self.plot.setYRange(0.0, height_mm, padding=0.0)

    def set_range(self, max_index: int) -> None:
        """Update the slider maximum to ``max_index`` without emitting change signals."""
        self.slider.blockSignals(True)
        self.slider.setRange(0, max_index)
        self.slider.blockSignals(False)

    def set_index(self, idx: int) -> None:
        """Move the slider to ``idx`` without emitting change signals."""
        self.slider.blockSignals(True)
        self.slider.setValue(idx)
        self.slider.blockSignals(False)

    def _on_scroll(self, step: int) -> None:
        new_idx = max(self.slider.minimum(), min(self.slider.maximum(), self.slider.value() + step))
        if new_idx != self.slider.value():
            self.slider.setValue(new_idx)

    def clear_contours(self) -> None:
        """Remove all ROI contour items from the plot."""
        for item in self._contour_items:
            self.plot.removeItem(item)
        self._contour_items.clear()

    def draw_contour(
        self,
        contour: np.ndarray,
        color: tuple[int, int, int],
        x_spacing_mm: float,
        y_spacing_mm: float,
    ) -> None:
        """Overlay a single ROI contour on the plot, scaled to physical millimetre coordinates."""
        # contour coords are (row, col); plot expects x,y
        x = contour[:, 1] * x_spacing_mm
        y = contour[:, 0] * y_spacing_mm
        pen = pg.mkPen(color=color, width=1)
        item = self.plot.plot(x, y, pen=pen)
        self._contour_items.append(item)


class TriPlanarWidget(QtWidgets.QWidget):
    """Three-plane MPR viewer displaying axial, sagittal, and coronal CT slices with dose and ROI overlays."""  # noqa: E501

    indicesChanged = QtCore.Signal(int, int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._ct: Volume3D | None = None
        self._dose: DoseVolume | None = None
        self._masks: dict[str, Volume3D] = {}
        self._mask_colors: dict[str, tuple[int, int, int]] = {}
        self._state: ViewerState | None = None

        layout = QtWidgets.QHBoxLayout(self)
        self.axial = _PlaneWidget("axial", 2)
        self.sagittal = _PlaneWidget("sagittal", 0)
        self.coronal = _PlaneWidget("coronal", 1)

        layout.addWidget(self.axial, stretch=1)
        layout.addWidget(self.sagittal, stretch=1)
        layout.addWidget(self.coronal, stretch=1)

        self.axial.indexChanged.connect(lambda i: self._set_axis_index(2, i))
        self.sagittal.indexChanged.connect(lambda i: self._set_axis_index(0, i))
        self.coronal.indexChanged.connect(lambda i: self._set_axis_index(1, i))

    def set_data(
        self,
        ct: Volume3D,
        state: ViewerState,
        masks: dict[str, Volume3D],
        dose: DoseVolume | None,
        mask_colors: dict[str, tuple[int, int, int]],
    ) -> None:
        """Initialise the widget with CT, dose, masks, and viewer state, then render.

        Args:
            ct: CT volume to display.
            state: Shared viewer state providing current slice indices and display flags.
            masks: ROI name to binary volume mapping.
            dose: Optional dose volume; ``None`` hides the dose overlay.
            mask_colors: RGB colour for each ROI name.
        """
        self._ct = ct
        self._state = state
        self._masks = masks
        self._dose = dose
        self._mask_colors = mask_colors

        x, y, z = ct.data.shape
        self.sagittal.set_range(x - 1)
        self.coronal.set_range(y - 1)
        self.axial.set_range(z - 1)

        self.sagittal.set_index(state.x_idx)
        self.coronal.set_index(state.y_idx)
        self.axial.set_index(state.z_idx)

        self.render_all()

    def set_active_dose(self, dose: DoseVolume | None) -> None:
        """Replace the displayed dose volume and trigger a full re-render."""
        self._dose = dose
        self.render_all()

    def _set_axis_index(self, axis: int, idx: int) -> None:
        if self._state is None:
            return
        if axis == 0:
            self._state.x_idx = idx
        elif axis == 1:
            self._state.y_idx = idx
        else:
            self._state.z_idx = idx

        self.render_all()
        self.indicesChanged.emit(self._state.x_idx, self._state.y_idx, self._state.z_idx)

    @staticmethod
    def _dose_lut() -> np.ndarray:
        lut = np.zeros((256, 4), dtype=np.ubyte)
        x = np.linspace(0.0, 1.0, 256)
        # Blue -> Green -> Red ramp
        red = np.clip((x - 0.5) * 2.0, 0.0, 1.0)
        green = 1.0 - np.abs(2.0 * x - 1.0)
        blue = np.clip((0.5 - x) * 2.0, 0.0, 1.0)
        lut[:, 0] = (255 * red).astype(np.ubyte)
        lut[:, 1] = (255 * green).astype(np.ubyte)
        lut[:, 2] = (255 * blue).astype(np.ubyte)
        # Keep zero dose transparent to avoid tinting the whole CT background,
        # but give non-zero low-dose bins a visibility floor.
        alpha = np.where(x <= 0.0, 0.0, 0.35 + 0.65 * (x**0.8))
        lut[:, 3] = (255 * alpha).astype(np.ubyte)
        lut[0, 3] = 0
        return lut

    def _render_plane(self, widget: _PlaneWidget, index: int) -> None:
        assert self._ct is not None
        assert self._state is not None

        plane = widget.plane
        x_spacing_mm, y_spacing_mm = self._plane_spacing_mm(plane)
        ct_slice = extract_slice(self._ct.data, plane=plane, index=index)
        lo, hi = np.percentile(ct_slice, [1, 99])
        if hi <= lo:
            hi = lo + 1.0
        height_px, width_px = ct_slice.shape
        widget.base_item.setRect(
            QtCore.QRectF(0.0, 0.0, width_px * x_spacing_mm, height_px * y_spacing_mm)
        )
        widget.base_item.setImage(
            ct_slice.astype(np.float32), levels=(float(lo), float(hi)), autoLevels=False
        )
        widget.set_view_rect(width_px * x_spacing_mm, height_px * y_spacing_mm)

        if self._dose is not None and self._state.dose_visible:
            dose_slice = extract_slice(self._dose.volume.data, plane=plane, index=index).astype(
                np.float32
            )
            dose_slice[dose_slice < self._state.dose_threshold] = 0.0
            dmax = float(np.max(self._dose.volume.data))
            if dmax <= 0.0:
                dmax = 1.0
            widget.dose_item.setRect(
                QtCore.QRectF(0.0, 0.0, width_px * x_spacing_mm, height_px * y_spacing_mm)
            )
            widget.dose_item.setImage(dose_slice, levels=(0.0, dmax), autoLevels=False)
            widget.dose_item.setLookupTable(self._dose_lut())
            widget.dose_item.setOpacity(self._state.dose_alpha)
        else:
            widget.dose_item.setImage(
                np.zeros_like(ct_slice, dtype=np.float32), levels=(0.0, 1.0), autoLevels=False
            )
            widget.dose_item.setOpacity(0.0)

        widget.clear_contours()
        for roi_name, mask in self._masks.items():
            if roi_name not in self._state.visible_masks:
                continue
            mask_slice = extract_slice(mask.data, plane=plane, index=index)
            contours = extract_contours(mask_slice)
            color = self._mask_colors.get(roi_name, (0, 255, 0))
            for contour in contours:
                widget.draw_contour(
                    contour, color, x_spacing_mm=x_spacing_mm, y_spacing_mm=y_spacing_mm
                )

    def _plane_spacing_mm(self, plane: str) -> tuple[float, float]:
        assert self._ct is not None
        spacing = np.abs(np.asarray(self._ct.spacing_mm, dtype=np.float32))
        if plane == "sagittal":
            return float(spacing[1]), float(spacing[2])
        if plane == "coronal":
            return float(spacing[0]), float(spacing[2])
        return float(spacing[0]), float(spacing[1])

    def render_all(self) -> None:
        """Redraw all three anatomical planes using the current state."""
        if self._ct is None or self._state is None:
            return
        self._render_plane(self.sagittal, self._state.x_idx)
        self._render_plane(self.coronal, self._state.y_idx)
        self._render_plane(self.axial, self._state.z_idx)
