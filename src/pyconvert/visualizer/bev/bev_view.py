"""Beam's-eye-view (BEV) widget for the visualiser.

Excluded from mypy checking (see ``pyproject.toml``).
"""

from __future__ import annotations

import threading

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from pyconvert.handlers.plan.control_point import leaf_row_edges
from pyconvert.visualizer.bev.bev_geometry import (
    background_notes,
    collimator_display_rotation_deg,
    mask_bounding_box,
    project_mask_any,
    render_bev_aperture,
    rotated_rect_corners,
    union_jaw_opening,
)
from pyconvert.visualizer.config import ViewerConfig
from pyconvert.visualizer.geometry import extract_contours
from pyconvert.visualizer.models import PlanControlPoint, PlanTimeline, Volume3D


def _beam_gather(
    volume_data: np.ndarray,
    spacing_mm: np.ndarray,
    gantry_angle_deg: float,
    out_cols: int,
    mm_per_px: float,
    center_vox_xy: tuple[float, float] | None = None,
) -> np.ndarray:
    """Return a (nz, out_cols) float32 projection at the given physical scale.

    Traces ``out_cols`` beams spaced ``mm_per_px`` mm apart, centred on the beam
    axis in X/Y, and integrates along the beam direction with a nearest-neighbour
    gather, so the volume is not rotated.

    Args:
        volume_data: CT array shape ``(X, Y, Z)``.
        spacing_mm: Voxel size in mm per axis, shape ``(3,)``.
        gantry_angle_deg: IEC 61217 gantry angle for a head-first supine patient: the beam
            travels along ``(-sin g, cos g)`` in LPS (0 = anterior -> posterior, 90 = from the
            patient's left); the output x-axis is ``(cos g, sin g)`` (MLC bank B positive).
        out_cols: Number of output columns (= width_px in the BEV image).
        mm_per_px: Physical millimetres per output pixel in both X and beam axes.
        center_vox_xy: In-plane beam-axis centre in voxel coordinates ``(cx, cy)``.
            Defaults to the CT geometric centre ``(nx/2, ny/2)`` when ``None``, which
            is correct only when the isocentre sits at the volume centre (e.g. after
            isocentric resampling). Pass the isocentre's voxel position for native
            volumes so the DRR aligns with the aperture.
    """
    nx, ny, nz = volume_data.shape
    sx, sy = float(spacing_mm[0]), float(spacing_mm[1])
    # Negated angle: the sampling map below then uses beam (-sin g, cos g) and x-axis
    # (cos g, sin g), i.e. IEC 61217 for a head-first supine patient in LPS.
    theta = np.deg2rad(-gantry_angle_deg)
    cos_t = float(np.cos(theta))
    sin_t = float(np.sin(theta))

    if center_vox_xy is None:
        cx, cy = nx * 0.5, ny * 0.5  # fallback: CT centre in voxel coordinates
    else:
        cx, cy = float(center_vox_xy[0]), float(center_vox_xy[1])

    # Perpendicular positions in mm relative to CT centre → voxel units.
    perp_mm = (np.arange(out_cols, dtype=np.float32) - out_cols * 0.5) * mm_per_px
    perp_vox_x = perp_mm / sx  # displacement along perpendicular X direction
    perp_vox_y = perp_mm / sy

    # Beam samples: enough to cross the full XY diagonal.
    half_diag = 0.5 * np.sqrt((nx * sx) ** 2 + (ny * sy) ** 2)
    n_samples = int(np.ceil(2 * half_diag / mm_per_px))
    t_mm = np.linspace(-half_diag, half_diag, n_samples, dtype=np.float32)
    t_vox_x = t_mm / sx
    t_vox_y = t_mm / sy

    # Perpendicular direction: (cos_t, -sin_t); beam direction: (sin_t, cos_t).
    xi = np.clip(
        (perp_vox_x[:, None] * cos_t + t_vox_x[None, :] * sin_t + cx).astype(np.int32),
        0,
        nx - 1,
    )
    yi = np.clip(
        (-perp_vox_y[:, None] * sin_t + t_vox_y[None, :] * cos_t + cy).astype(np.int32),
        0,
        ny - 1,
    )
    # Gather (out_cols, n_samples, nz) → sum over beam → (out_cols, nz) → (nz, out_cols).
    return volume_data[xi, yi, :].sum(axis=1).T.astype(np.float32)


def _iso_voxel_center(
    volume: Volume3D, isocenter_mm: tuple[float, float, float] | None
) -> tuple[float, float, float]:
    """Return the isocentre's ``(cx, cy, cz)`` position in voxel coordinates.

    Falls back to the volume's geometric centre per axis when ``isocenter_mm`` is
    ``None``. Assumes axis-aligned geometry (matching ``create_nifti_affine``) and
    an LPS origin with positive spacing (the convention both viewer load paths feed
    in after normalisation).
    """
    nx, ny, nz = volume.data.shape
    spacing = np.asarray(volume.spacing_mm, dtype=np.float64)
    origin = np.asarray(volume.origin_mm, dtype=np.float64)
    sx, sy, sz = float(spacing[0]), float(spacing[1]), float(abs(spacing[2]))
    if isocenter_mm is not None and len(isocenter_mm) == 3:
        cx = (float(isocenter_mm[0]) - origin[0]) / sx
        cy = (float(isocenter_mm[1]) - origin[1]) / sy
        cz = (float(isocenter_mm[2]) - origin[2]) / sz
        return cx, cy, cz
    return nx * 0.5, ny * 0.5, nz * 0.5


def _ct_attenuation(volume: Volume3D) -> np.ndarray:
    """CT values mapped to a non-negative attenuation proxy for the DRR (clip to [-300, 2000] HU).

    Args:
        volume: CT volume.

    Returns:
        np.ndarray: float32 array of the same shape (computed once per CT by the viewer).
    """
    return np.clip(np.asarray(volume.data, dtype=np.float32), -300.0, 2000.0) + 300.0


def _render_drr(
    volume: Volume3D,
    width_px: int,
    height_px: int,
    gantry_angle_deg: float,
    mm_per_px: float = 1.0,
    isocenter_mm: tuple[float, float, float] | None = None,
    attenuation: np.ndarray | None = None,
) -> np.ndarray:
    """Render a BEV DRR by integrating CT values along the beam direction.

    The output is ``width_px × height_px`` pixels at ``mm_per_px`` physical
    resolution, centred on the treatment isocentre (or the CT centre as fallback).

    Args:
        volume: CT volume with spacing and origin.
        width_px: Output image width in pixels.
        height_px: Output image height in pixels (SI direction).
        gantry_angle_deg: IEC gantry angle.
        mm_per_px: Physical mm per output pixel; default 1.0 matches the BEV
            aperture coordinate system (1 px = 1 mm).
        isocenter_mm: Treatment isocentre ``(x, y, z)`` in mm (LPS). Centres the DRR
            in-plane and in Z on the beam axis; ``None`` falls back to the CT centre.
        attenuation: Precomputed :func:`_ct_attenuation` of ``volume`` (the viewer caches it,
            as it is the same for every angle); computed if None.
    """
    ct = np.asarray(volume.data)
    if ct.ndim != 3:
        return np.zeros((height_px, width_px), dtype=np.uint8)

    nx, ny, nz = ct.shape
    if nx == 0 or ny == 0 or nz == 0:
        return np.zeros((height_px, width_px), dtype=np.uint8)

    spacing = np.asarray(volume.spacing_mm, dtype=np.float64)
    sz = float(abs(spacing[2]))
    ct_att = attenuation if attenuation is not None else _ct_attenuation(volume)

    iso_x_vox, iso_y_vox, iso_z_vox = _iso_voxel_center(volume, isocenter_mm)

    # Row 0 = caudal (bottom of image in display), row height_px-1 = cranial (top).
    # Z voxel index increases cranially; row index increases downward → same direction.
    row_offsets = (np.arange(height_px, dtype=np.float32) - height_px * 0.5) * mm_per_px / sz
    z_vox = np.clip((iso_z_vox + row_offsets).astype(np.int32), 0, nz - 1)

    # Project along the beam only the slices the image shows → (rows, width_px).
    z_lo, z_hi = int(z_vox.min()), int(z_vox.max()) + 1
    drr_nz_cols = _beam_gather(
        ct_att[:, :, z_lo:z_hi],
        spacing,
        gantry_angle_deg,
        out_cols=width_px,
        mm_per_px=mm_per_px,
        center_vox_xy=(iso_x_vox, iso_y_vox),
    )

    if drr_nz_cols.max() <= 0.0:
        return np.zeros((height_px, width_px), dtype=np.uint8)

    out = drr_nz_cols[z_vox - z_lo, :].astype(np.float32)

    pmin, pmax = np.percentile(out, [5, 95])
    if pmax <= pmin:
        pmax = pmin + 1.0
    return np.clip((out - pmin) / (pmax - pmin) * 255.0, 0, 255).astype(np.uint8)


class BEVView(QtWidgets.QWidget):
    """Beam's-eye-view widget rendering a DRR background with MLC/jaw aperture and structure overlays."""  # noqa: E501

    def __init__(
        self,
        config: ViewerConfig,
        ct: Volume3D,
        masks: dict[str, Volume3D] | None = None,
        mask_colors: dict[str, tuple[int, int, int]] | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self._config = config
        self._ct = ct
        self._masks = masks or {}
        self._mask_colors = mask_colors or {}

        layout = QtWidgets.QVBoxLayout(self)
        self.plot = pg.PlotWidget()
        self.plot.setAspectLocked(True)  # Lock aspect ratio to square
        self.plot.hideAxis("left")
        self.plot.hideAxis("bottom")
        self.plot.setLabel("bottom", "X (mm)")
        self.plot.setLabel("left", "Y (mm)")

        self.image_item = pg.ImageItem(axisOrder="row-major")
        self.plot.addItem(self.image_item)

        layout.addWidget(self.plot, stretch=1)

        self.status_label = QtWidgets.QLabel("No plan loaded")
        self.status_label.setStyleSheet("font-family: monospace; font-size: 9pt;")
        layout.addWidget(self.status_label)

        self._leaf_items: list[pg.GraphicsObject] = []
        self._jaw_items: list[pg.GraphicsObject] = []
        self._diff_items: list[pg.GraphicsObject] = []
        self._structure_items: list[pg.PlotDataItem] = []
        self._ct_drr_cache: dict[tuple, np.ndarray] = {}
        self._structure_contour_cache: dict[tuple, list[np.ndarray]] = {}
        self._ct_attenuation_cache: np.ndarray | None = None  # same for every angle
        # Bounding box per mask array (masks never change; avoids a full-volume scan per angle).
        self._mask_bbox_cache: dict[int, tuple[int, int, int, int, int, int] | None] = {}
        self._cache_lock = threading.Lock()
        self._warmup_thread: threading.Thread | None = None

    @staticmethod
    def _angle_key(angle_deg: float) -> float:
        return round(float(angle_deg) % 360.0, 3)

    def _get_ct_drr(
        self,
        width_px: int,
        height_px: int,
        gantry_angle_deg: float,
        isocenter_mm: tuple[float, float, float] | None,
    ) -> np.ndarray:
        iso_key = (
            tuple(round(float(v), 2) for v in isocenter_mm) if isocenter_mm is not None else None
        )
        key = (int(width_px), int(height_px), self._angle_key(gantry_angle_deg), iso_key)
        with self._cache_lock:
            cached = self._ct_drr_cache.get(key)
        if cached is not None:
            return cached
        with self._cache_lock:
            attenuation = self._ct_attenuation_cache
        if attenuation is None:
            attenuation = _ct_attenuation(self._ct)
            with self._cache_lock:
                self._ct_attenuation_cache = attenuation
        drr = _render_drr(
            self._ct,
            attenuation=attenuation,
            width_px=width_px,
            height_px=height_px,
            gantry_angle_deg=gantry_angle_deg,
            isocenter_mm=isocenter_mm,
        )
        with self._cache_lock:
            self._ct_drr_cache[key] = drr
        return drr

    def _get_structure_contours(
        self,
        roi_name: str,
        mask: Volume3D,
        width_px: int,
        height_px: int,
        gantry_angle_deg: float,
        isocenter_mm: tuple[float, float, float] | None,
    ) -> list[np.ndarray]:
        iso_key = (
            tuple(round(float(v), 2) for v in isocenter_mm) if isocenter_mm is not None else None
        )
        key = (roi_name, int(width_px), int(height_px), self._angle_key(gantry_angle_deg), iso_key)
        with self._cache_lock:
            cached = self._structure_contour_cache.get(key)
        if cached is not None:
            return cached

        proj = self._project_structure_mask(
            mask,
            width_px=width_px,
            height_px=height_px,
            gantry_angle_deg=gantry_angle_deg,
            isocenter_mm=isocenter_mm,
        )
        contours = extract_contours(proj)
        with self._cache_lock:
            self._structure_contour_cache[key] = contours
        return contours

    @staticmethod
    def _sample_angles(angles: list[float], max_angles: int | None) -> list[float]:
        if max_angles is None or max_angles <= 0 or len(angles) <= max_angles:
            return angles
        if max_angles == 1:
            return [angles[0]]
        idxs = np.linspace(0, len(angles) - 1, num=max_angles, dtype=int)
        return [angles[i] for i in idxs]

    def precompute_for_plan(
        self,
        plan: PlanTimeline | None,
        include_structures: bool = False,
        max_angles: int | None = 24,
        async_mode: bool = False,
    ) -> None:
        """Warm up the DRR (and optionally structure-contour) cache for all gantry angles in a plan.

        Args:
            plan: Plan whose control-point gantry angles should be precomputed.
            include_structures: If ``True``, also pre-render structure contour projections.
            max_angles: Cap on unique angles to precompute per leaf-height bucket; ``None``
                means no cap.
            async_mode: Run precomputation in a background thread (or process pool) when
                ``True``.
        """
        if plan is None or not plan.beams:
            return

        width_px = int(self._config.bev_width_px)

        # Build (height_px, angle, iso_z) requests per beam, then deduplicate.
        # Group by (height_px, iso_z_key) to apply angle cap within each group.
        from collections import defaultdict

        IsoT = tuple[float, float, float] | None
        groups: dict[tuple[int, IsoT], list[float]] = defaultdict(list)
        for beam in plan.beams:
            iso_mm: IsoT = (
                (
                    float(beam.isocenter_mm[0]),
                    float(beam.isocenter_mm[1]),
                    float(beam.isocenter_mm[2]),
                )
                if beam.isocenter_mm and len(beam.isocenter_mm) == 3
                else None
            )
            for cp in beam.control_points:
                # The canvas height render() will use for this beam: the extent of its leaf
                # bank (from the leaf boundaries), not the leaf count times a fixed height.
                n_leaf = int(np.asarray(cp.leaf_positions_mm).shape[0])
                row_edges = leaf_row_edges(
                    n_leaf, int(self._config.bev_leaf_height_px), beam.leaf_boundaries_mm
                )
                height_px = max(1, int(row_edges[-1]))
                groups[(height_px, iso_mm)].append(self._angle_key(cp.gantry_angle_deg))

        warmup_requests: list[tuple[int, float, IsoT]] = []
        for (height_px, iso_mm), angles in groups.items():
            sampled = self._sample_angles(sorted(set(angles)), max_angles=max_angles)
            for angle in sampled:
                warmup_requests.append((height_px, angle, iso_mm))

        def _work() -> None:
            for height_px, angle, iso_mm in warmup_requests:
                self._get_ct_drr(
                    width_px=width_px,
                    height_px=height_px,
                    gantry_angle_deg=angle,
                    isocenter_mm=iso_mm,
                )
                if include_structures:
                    for roi_name, mask in self._masks.items():
                        self._get_structure_contours(
                            roi_name=roi_name,
                            mask=mask,
                            width_px=width_px,
                            height_px=height_px,
                            gantry_angle_deg=angle,
                            isocenter_mm=iso_mm,
                        )

        if async_mode:
            if self._warmup_thread is not None and self._warmup_thread.is_alive():
                return
            self._warmup_thread = threading.Thread(target=_work, daemon=True)
            self._warmup_thread.start()
            return

        _work()

    def clear_overlay(self) -> None:
        """Remove all MLC, jaw, diff, and structure overlay items from the plot."""
        for item in self._leaf_items + self._jaw_items + self._diff_items + self._structure_items:
            self.plot.removeItem(item)
        self._leaf_items.clear()
        self._jaw_items.clear()
        self._diff_items.clear()
        self._structure_items.clear()

    def _compute_leaf_diff_rects(
        self,
        current_leaf_mm: np.ndarray,
        compare_leaf_mm: np.ndarray,
        width_px: int,
        leaf_height_px: int,
    ) -> tuple[list[QtCore.QRectF], list[QtCore.QRectF]]:
        """Return (outside_red_rects, inside_green_rects) for per-leaf edge differences."""
        cur = np.asarray(current_leaf_mm, dtype=np.float32)
        cmpv = np.asarray(compare_leaf_mm, dtype=np.float32)
        if cur.shape != cmpv.shape or cur.ndim != 2 or cur.shape[1] != 2:
            return [], []

        n_leaf = cur.shape[0]
        center_x = width_px * 0.5
        outside_rects: list[QtCore.QRectF] = []
        inside_rects: list[QtCore.QRectF] = []

        for i in range(n_leaf):
            y1 = float(i * leaf_height_px)
            y2 = float((i + 1) * leaf_height_px)

            cur_l = center_x + float(cur[i, 0])
            cur_r = center_x + float(cur[i, 1])
            cmp_l = center_x + float(cmpv[i, 0])
            cmp_r = center_x + float(cmpv[i, 1])

            # Left bank: smaller x is further outside, larger x moves inward.
            if abs(cmp_l - cur_l) >= 0.5:
                xl, xr = sorted((cur_l, cmp_l))
                rect = QtCore.QRectF(xl, y1, xr - xl, y2 - y1)
                if cmp_l < cur_l:
                    outside_rects.append(rect)
                else:
                    inside_rects.append(rect)

            # Right bank: larger x is further outside, smaller x moves inward.
            if abs(cmp_r - cur_r) >= 0.5:
                xl, xr = sorted((cur_r, cmp_r))
                rect = QtCore.QRectF(xl, y1, xr - xl, y2 - y1)
                if cmp_r > cur_r:
                    outside_rects.append(rect)
                else:
                    inside_rects.append(rect)

        return outside_rects, inside_rects

    def _draw_hatched_rects(
        self,
        rects: list[QtCore.QRectF],
        color: tuple[int, int, int, int],
        style: QtCore.Qt.BrushStyle,
    ) -> None:
        r, g, b, a = color
        brush = QtGui.QBrush(QtGui.QColor(r, g, b, a), style)
        pen = QtGui.QPen(QtGui.QColor(r, g, b, min(255, a + 40)))
        pen.setWidth(1)

        for qrect in rects:
            if qrect.width() <= 0.0 or qrect.height() <= 0.0:
                continue
            item = QtWidgets.QGraphicsRectItem(qrect)
            item.setBrush(brush)
            item.setPen(pen)
            self.plot.addItem(item)
            self._diff_items.append(item)

    def _project_structure_mask(
        self,
        mask: Volume3D,
        width_px: int,
        height_px: int,
        gantry_angle_deg: float,
        isocenter_mm: tuple[float, float, float] | None = None,
    ) -> np.ndarray:
        m = np.asarray(mask.data) > 0
        if m.ndim != 3:
            return np.zeros((height_px, width_px), dtype=np.uint8)

        nx, ny, nz = m.shape
        if nx == 0 or ny == 0 or nz == 0:
            return np.zeros((height_px, width_px), dtype=np.uint8)

        spacing = np.asarray(mask.spacing_mm, dtype=np.float64)
        sz = float(abs(spacing[2]))
        iso_x_vox, iso_y_vox, iso_z_vox = _iso_voxel_center(mask, isocenter_mm)
        # Boolean projection over the structure's bounding box only (fast on native grids).
        bbox_key = id(mask.data)
        with self._cache_lock:
            known = bbox_key in self._mask_bbox_cache
            bbox = self._mask_bbox_cache.get(bbox_key)
        if not known:
            bbox = mask_bounding_box(m)
            with self._cache_lock:
                self._mask_bbox_cache[bbox_key] = bbox
        proj_zx = project_mask_any(
            m,
            spacing,
            gantry_angle_deg,
            out_cols=width_px,
            mm_per_px=1.0,
            center_vox_xy=(iso_x_vox, iso_y_vox),
            bbox=bbox,
        )
        row_offsets = (np.arange(height_px, dtype=np.float32) - height_px * 0.5) / sz
        z_float = iso_z_vox + row_offsets
        z_vox = np.clip(z_float.astype(np.int32), 0, nz - 1)
        inside = (z_float >= 0) & (z_float < nz)  # rows beyond the volume stay empty
        return (proj_zx[z_vox, :] & inside[:, None]).astype(np.uint8)

    def _draw_structure_contours(
        self,
        visible_masks: set[str],
        width_px: int,
        height_px: int,
        gantry_angle_deg: float,
        isocenter_mm: tuple[float, float, float] | None = None,
    ) -> None:
        for roi_name, mask in self._masks.items():
            if roi_name not in visible_masks:
                continue
            contours = self._get_structure_contours(
                roi_name=roi_name,
                mask=mask,
                width_px=width_px,
                height_px=height_px,
                gantry_angle_deg=gantry_angle_deg,
                isocenter_mm=isocenter_mm,
            )
            color = self._mask_colors.get(roi_name, (0, 255, 0))
            pen = pg.mkPen(color=color, width=1)
            for contour in contours:
                x = contour[:, 1]
                y = contour[:, 0]
                item = self.plot.plot(x, y, pen=pen)
                self._structure_items.append(item)

    def render(
        self,
        cp: PlanControlPoint,
        beam_meterset: float,
        beam_number: int,
        visible_masks: set[str] | None = None,
        next_cp: PlanControlPoint | None = None,
        compare_cp: PlanControlPoint | None = None,
        compare_next_cp: PlanControlPoint | None = None,
        primary_label: str = "Primary",
        compare_label: str = "Compare",
        compare_beam_meterset: float | None = None,
        isocenter_mm: list[float] | None = None,
        leaf_boundaries_mm: np.ndarray | None = None,
        compare_leaf_boundaries_mm: np.ndarray | None = None,
        patient_support_angle_deg: float | None = None,
        patient_position: str | None = None,
    ) -> None:
        """Render DRR background + MLC/jaw aperture + semi-transparent overlays.

        ``leaf_boundaries_mm`` (and ``compare_leaf_boundaries_mm`` for the compared plan) are
        the beam's MLCX leaf position boundaries. With them every leaf is drawn between its two
        boundaries, so the aperture lines up with the jaws, the DRR and the structure contours,
        which are all placed in mm. Without them every leaf gets the same height.

        ``patient_support_angle_deg`` and ``patient_position`` are the beam's couch angle and
        patient position. The background is drawn for couch 0 and head-first supine whatever
        they are; for any other beam the status line says that it does not apply.
        """
        width_px = self._config.bev_width_px

        # Render aperture and get rectangles
        aperture, leaf_rects, jaw_rects = render_bev_aperture(
            cp.leaf_positions_mm,
            cp.asymy_mm,
            width_px=width_px,
            leaf_height_px=self._config.bev_leaf_height_px,
            leaf_boundaries_mm=leaf_boundaries_mm,
            asymx_mm=cp.asymx_mm,
        )

        # The canvas height is the extent of the leaf bank (its middle row is the beam axis).
        actual_height = aperture.shape[0]

        # The isocenter (mm, LPS) centres the DRR in-plane and in Z on the beam axis.
        iso_mm: tuple[float, float, float] | None = (
            (float(isocenter_mm[0]), float(isocenter_mm[1]), float(isocenter_mm[2]))
            if isocenter_mm is not None and len(isocenter_mm) == 3
            else None
        )

        # Render DRR background (from cache if available)
        drr = self._get_ct_drr(
            width_px=width_px,
            height_px=actual_height,
            gantry_angle_deg=cp.gantry_angle_deg,
            isocenter_mm=iso_mm,
        )

        # Use plain greyscale DRR background. Leaf/jaw blockers are shown as overlays.
        rgb_img = np.stack([drr, drr, drr], axis=2)

        self.image_item.setImage(rgb_img)

        # Draw semi-transparent leaf and jaw rectangles on top
        self.clear_overlay()
        self._draw_structure_contours(
            visible_masks=visible_masks or set(),
            width_px=width_px,
            height_px=actual_height,
            gantry_angle_deg=cp.gantry_angle_deg,
            isocenter_mm=iso_mm,
        )
        # Leaves and jaws turn with the collimator about the beam axis (the canvas centre);
        # the DRR and the structure contours above do not, they live in the gantry frame.
        axis_xy = (width_px * 0.5, actual_height * 0.5)
        rotation = collimator_display_rotation_deg(cp.collimator_angle_deg)
        # Leaves are blockers (closed regions), jaws are collimator blocks.
        # Primary plan: green. Compare plan (if present): orange.
        if compare_cp is not None:
            # Use the outermost jaw extent from both plans for leaf blocker clipping (empty for
            # a jaw pair one of the plans does not have: nothing is clipped in that direction).
            union_asymy = union_jaw_opening(cp.asymy_mm, compare_cp.asymy_mm)
            union_asymx = union_jaw_opening(cp.asymx_mm, compare_cp.asymx_mm)
            _, leaf_rects, _ = render_bev_aperture(
                cp.leaf_positions_mm,
                union_asymy,
                width_px=width_px,
                leaf_height_px=self._config.bev_leaf_height_px,
                leaf_boundaries_mm=leaf_boundaries_mm,
                asymx_mm=union_asymx,
            )
            compare_aperture, compare_leaf_rects, _ = render_bev_aperture(
                compare_cp.leaf_positions_mm,
                union_asymy,
                width_px=width_px,
                leaf_height_px=self._config.bev_leaf_height_px,
                leaf_boundaries_mm=compare_leaf_boundaries_mm,
                asymx_mm=union_asymx,
            )
            _, _, compare_jaw_rects = render_bev_aperture(
                compare_cp.leaf_positions_mm,
                compare_cp.asymy_mm,
                width_px=width_px,
                leaf_height_px=self._config.bev_leaf_height_px,
                leaf_boundaries_mm=compare_leaf_boundaries_mm,
                asymx_mm=compare_cp.asymx_mm,
            )
            # The compared plan is drawn on the primary plan's canvas. If its leaf bank has
            # another extent its own canvas has another height; both have the beam axis on
            # their middle row, so shifting by half the difference puts the axes together.
            row_shift = (actual_height - compare_aperture.shape[0]) // 2
            if row_shift != 0:
                compare_leaf_rects = [
                    rect._replace(y1=rect.y1 + row_shift, y2=rect.y2 + row_shift)
                    for rect in compare_leaf_rects
                ]
                compare_jaw_rects = [
                    rect._replace(y1=rect.y1 + row_shift, y2=rect.y2 + row_shift)
                    for rect in compare_jaw_rects
                ]
            compare_rotation = collimator_display_rotation_deg(compare_cp.collimator_angle_deg)
            primary = {"rotation_deg": rotation, "center_xy": axis_xy}
            compared = {"rotation_deg": compare_rotation, "center_xy": axis_xy}
            self._draw_rectangles(leaf_rects, color=(30, 170, 30, 95), target="leaf", **primary)
            self._draw_rectangles(jaw_rects, color=(30, 170, 30, 80), target="jaw", **primary)
            self._draw_rectangles(
                compare_leaf_rects, color=(220, 140, 30, 95), target="leaf", **compared
            )
            self._draw_rectangles(
                compare_jaw_rects, color=(220, 140, 30, 80), target="jaw", **compared
            )
        else:
            self._draw_rectangles(
                leaf_rects,
                color=(30, 170, 30, 95),
                target="leaf",
                rotation_deg=rotation,
                center_xy=axis_xy,
            )
            self._draw_rectangles(
                jaw_rects,
                color=(200, 100, 50, 80),
                target="jaw",
                rotation_deg=rotation,
                center_xy=axis_xy,
            )

        collimator_txt = (
            "Coll not stated (drawn at 0°)"
            if cp.collimator_angle_deg is None
            else f"Coll {cp.collimator_angle_deg:.1f}°"
        )
        abs_mu = beam_meterset * cp.cumulative_meterset_weight
        if next_cp is not None:
            delta_mu = beam_meterset * (
                next_cp.cumulative_meterset_weight - cp.cumulative_meterset_weight
            )
        else:
            delta_mu = 0.0

        if compare_cp is not None and compare_beam_meterset is not None:
            cmp_mu = compare_beam_meterset * compare_cp.cumulative_meterset_weight
            cmp_delta_mu = (
                compare_beam_meterset
                * (
                    compare_next_cp.cumulative_meterset_weight
                    - compare_cp.cumulative_meterset_weight
                )
                if compare_next_cp is not None
                else 0.0
            )
            color_hint = f"🟢 {primary_label}   🟠 {compare_label}"
            status_txt = (
                f"{color_hint} | "
                f"Beam {beam_number} | Gantry {cp.gantry_angle_deg:.1f}° | {collimator_txt} | "
                f"CMW {cp.cumulative_meterset_weight:.4f} / {compare_cp.cumulative_meterset_weight:.4f} | "  # noqa: E501
                f"MU {abs_mu:.2f} / {cmp_mu:.2f} | "
                f"ΔMU {delta_mu:.2f} / {cmp_delta_mu:.2f}"
            )
        else:
            status_txt = (
                f"Beam {beam_number} | Gantry {cp.gantry_angle_deg:.1f}° | {collimator_txt} | "
                f"CMW {cp.cumulative_meterset_weight:.4f} | MU {abs_mu:.2f} | "
                f"ΔMU {delta_mu:.2f} | Active={cp.is_active}"
            )
        for note in background_notes(patient_support_angle_deg, patient_position):
            status_txt += f" | {note}"
        self.status_label.setText(status_txt)

    def _draw_rectangles(
        self,
        rects: list,
        color: tuple[int, int, int, int],
        target: str,
        rotation_deg: float = 0.0,
        center_xy: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        """Draw semi-transparent rectangles, turned about ``center_xy`` by ``rotation_deg``.

        Each rectangle is drawn as the polygon of its four turned corners (for 0 degrees that
        polygon is the rectangle itself). ``rotation_deg`` is counter-clockwise on the canvas.
        """
        r, g, b, a = color
        brush = QtGui.QBrush(QtGui.QColor(r, g, b, a))
        pen = QtGui.QPen(QtGui.QColor(r, g, b))
        pen.setWidth(1)

        for rect in rects:
            corners = rotated_rect_corners(rect, rotation_deg, center_xy)
            polygon = QtGui.QPolygonF([QtCore.QPointF(float(x), float(y)) for x, y in corners])
            gfx_item = QtWidgets.QGraphicsPolygonItem(polygon)
            gfx_item.setBrush(brush)
            gfx_item.setPen(pen)
            self.plot.addItem(gfx_item)
            if target == "jaw":
                self._jaw_items.append(gfx_item)
            else:
                self._leaf_items.append(gfx_item)
