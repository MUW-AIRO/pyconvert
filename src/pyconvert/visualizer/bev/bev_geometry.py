from __future__ import annotations

from typing import NamedTuple

import numpy as np

from pyconvert.handlers.plan.control_point import leaf_row_edges


class BEVRect(NamedTuple):
    """Axis-aligned rectangle in pixel space used to describe MLC leaf and jaw blocker regions."""

    x1: int
    y1: int
    x2: int
    y2: int
    opacity: float = 1.0


#: Sense of the collimator angle in the beam's-eye view. The view is drawn as seen from the
#: radiation source, with the leaf travel (X) to the right and Y up. IEC 61217 counts the
#: BEAM LIMITING DEVICE angle counter-clockwise as seen from the source, i.e. counter-clockwise
#: in this view: +1. (-1 would mirror it.)
COLLIMATOR_DISPLAY_SIGN = 1.0


def collimator_display_rotation_deg(collimator_angle_deg: float | None) -> float:
    """Return the counter-clockwise rotation (degrees) to draw a collimator angle with.

    Args:
        collimator_angle_deg: The control point's ``BeamLimitingDeviceAngle``; None when the
            plan data states none.

    Returns:
        float: The display rotation; 0.0 for a collimator angle that is not stated.
    """
    if collimator_angle_deg is None:
        return 0.0
    return COLLIMATOR_DISPLAY_SIGN * float(collimator_angle_deg)


#: The one setup the beam's-eye-view background (DRR, structure contours) is drawn for.
BACKGROUND_PATIENT_POSITION = "HFS"
#: Couch angles closer to 0 than this (degrees) count as 0; it is half the displayed precision.
_COUCH_ANGLE_TOLERANCE_DEG = 0.05


def background_notes(
    patient_support_angle_deg: float | None, patient_position: str | None
) -> list[str]:
    """Return what the viewer must say about a beam's anatomy background.

    The DRR and the structure contours are projected for a head-first supine patient on a couch
    at 0 degrees: the projection runs inside the axial slices, so it cannot show a beam with a
    rotated couch, and the left/right and head/foot sense is that of head-first supine. For
    any other beam the background does not show what the beam sees. Leaves and jaws are not
    affected (they are drawn in the collimator's own frame).

    Args:
        patient_support_angle_deg: The beam's couch angle; None when the plan data states none.
        patient_position: The beam's patient position (e.g. ``"HFS"``); None when not stated.

    Returns:
        list[str]: Notes for the status line, empty for a beam the background is valid for.
        One note lists every reason the background does not apply; a value the plan data does
        not state gets its own "not stated" note.
    """
    notes: list[str] = []
    reasons: list[str] = []
    if patient_support_angle_deg is None:
        notes.append("couch angle not stated")
    else:
        off_zero = abs((float(patient_support_angle_deg) + 180.0) % 360.0 - 180.0)
        if off_zero > _COUCH_ANGLE_TOLERANCE_DEG:
            reasons.append(f"couch {float(patient_support_angle_deg):.1f}°")
    position = None if patient_position is None else str(patient_position).strip().upper()
    if not position:
        notes.append("patient position not stated")
    elif position != BACKGROUND_PATIENT_POSITION:
        reasons.append(f"patient position {position}")
    if reasons:
        notes.insert(
            0,
            "ANATOMY BACKGROUND DOES NOT APPLY TO THIS BEAM ("
            + ", ".join(reasons)
            + f"; it is drawn for couch 0°, {BACKGROUND_PATIENT_POSITION})",
        )
    return notes


def rotated_rect_corners(
    rect: BEVRect, rotation_deg: float, center_xy: tuple[float, float]
) -> np.ndarray:
    """Return the four corners of a rectangle turned about a point.

    Leaves and jaws are laid out for a collimator angle of 0 (axis-aligned rectangles). The
    collimator turns about the beam axis, so each rectangle is turned about the beam axis's
    position on the canvas.

    Args:
        rect: The axis-aligned rectangle (canvas coordinates: x to the right, y up).
        rotation_deg: Rotation in degrees, counter-clockwise for a y-up frame.
        center_xy: The point to turn about (the beam axis on the canvas).

    Returns:
        np.ndarray: Shape ``(4, 2)``, the corners ``(x, y)`` in the order (x1, y1), (x2, y1),
        (x2, y2), (x1, y2) of the unrotated rectangle. For 0 degrees these are its own corners.
    """
    corners = np.array(
        [[rect.x1, rect.y1], [rect.x2, rect.y1], [rect.x2, rect.y2], [rect.x1, rect.y2]],
        dtype=np.float64,
    )
    if rotation_deg % 360.0 == 0.0:
        return corners
    angle = np.deg2rad(rotation_deg)
    cos_a, sin_a = float(np.cos(angle)), float(np.sin(angle))
    center = np.asarray(center_xy, dtype=np.float64)
    offsets = corners - center
    rotated = np.empty_like(offsets)
    rotated[:, 0] = offsets[:, 0] * cos_a - offsets[:, 1] * sin_a
    rotated[:, 1] = offsets[:, 0] * sin_a + offsets[:, 1] * cos_a
    return rotated + center


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def union_jaw_opening(first: np.ndarray | None, second: np.ndarray | None) -> np.ndarray:
    """Return the outermost opening of two jaw pairs (used when two plans share one canvas).

    Args:
        first: One jaw pair ``[a, b]`` in mm, or None / empty for "no such jaws".
        second: The other jaw pair, likewise.

    Returns:
        np.ndarray: ``[min, max]`` over both pairs. Empty when either plan has no such jaws:
        its field is then not limited in that direction, so neither is the union.
    """
    pairs = [
        np.asarray(pair, dtype=np.float32).reshape(-1) if pair is not None else np.zeros(0)
        for pair in (first, second)
    ]
    if any(pair.size < 2 for pair in pairs):
        return np.zeros(0, dtype=np.float32)
    return np.array(
        [min(float(pair.min()) for pair in pairs), max(float(pair.max()) for pair in pairs)],
        dtype=np.float32,
    )


def render_bev_aperture(
    leaf_positions_mm: np.ndarray,
    asymy_mm: np.ndarray | None,
    width_px: int = 400,
    leaf_height_px: int = 5,
    leaf_boundaries_mm: np.ndarray | None = None,
    asymx_mm: np.ndarray | None = None,
) -> tuple[np.ndarray, list[BEVRect], list[BEVRect]]:
    """
    Return aperture image, leaf rectangles, and jaw rectangles.

    The image has one pixel per mm and its middle row lies on the beam axis. With
    ``leaf_boundaries_mm`` every leaf row lies between its two boundaries, so leaves of unequal
    width are drawn with their real height and the aperture lines up with the jaws and with
    anything else placed in mm (DRR, structure contours). Without, every leaf gets
    ``leaf_height_px`` rows, which is only right for equally wide leaves of that width.

    Args:
        leaf_positions_mm: shape [num_leaves, 2] with (left_pos, right_pos) in mm
        asymy_mm: shape [2] with lower and upper Y jaw positions in mm; None or empty for a beam
            without Y jaws (no row is hidden and no Y jaw is drawn)
        width_px: BEV image width (should match physical projection width)
        leaf_height_px: height of each leaf stripe in pixels when no boundaries are given
        leaf_boundaries_mm: the num_leaves + 1 leaf position boundaries in mm, or None
        asymx_mm: shape [2] with the two X jaw positions in mm; None or empty for a beam without
            X jaws. The X jaws limit the field along the leaf travel direction.

    Returns:
        (aperture_image, leaf_rects, jaw_rects)
        - aperture_image: [height, width] binary mask (1 = open, 0 = blocked)
        - leaf_rects: list of BEVRect for the leaf blockers (closed regions) inside the jaw
          opening
        - jaw_rects: list of BEVRect for each jaw that hides part of the canvas (Y jaws above
          and below the opening, X jaws left and right of it)
    """
    leaves = np.asarray(leaf_positions_mm, dtype=np.float32)
    if leaves.ndim != 2 or leaves.shape[1] != 2:
        raise ValueError("leaf_positions_mm must have shape [num_leaf_pairs, 2]")

    n_leaf = leaves.shape[0]
    row_edges = leaf_row_edges(n_leaf, leaf_height_px, leaf_boundaries_mm)
    height_px = int(row_edges[-1])
    img = np.zeros((height_px, width_px), dtype=np.float32)
    center_x = width_px // 2
    center_y = height_px // 2

    leaf_rects: list[BEVRect] = []
    open_bands: list[tuple[int, int, int, int]] = []

    for i, pair in enumerate(leaves):
        left = int(round(center_x + float(pair[0])))
        right = int(round(center_x + float(pair[1])))
        x1 = _clamp(min(left, right), 0, width_px - 1)
        x2 = _clamp(max(left, right), 0, width_px)

        y1 = int(row_edges[i])
        y2 = int(row_edges[i + 1])
        if x2 > x1:
            img[y1:y2, x1:x2] = 1.0
        open_bands.append((x1, x2, y1, y2))

    def _opening(pair: np.ndarray | None, center: int, size: int) -> tuple[int, int]:
        """Pixel edges of one jaw pair's opening; the whole canvas for a beam without it."""
        values = np.zeros(0) if pair is None else np.asarray(pair, dtype=np.float32).reshape(-1)
        if values.size < 2:
            return 0, size
        # Both edges may reach the canvas edge (0 or size): a jaw that is open to or beyond
        # the edge hides nothing.
        low = _clamp(int(round(center + float(min(values[0], values[1])))), 0, size)
        high = _clamp(int(round(center + float(max(values[0], values[1])))), 0, size)
        return low, high

    jaw_low, jaw_high = _opening(asymy_mm, center_y, height_px)  # rows left open by the Y jaws
    x_low, x_high = _opening(asymx_mm, center_x, width_px)  # columns left open by the X jaws

    # Jaw regions: Y jaws above and below the opening, X jaws left and right of it (drawn only
    # between the Y jaws, so the rectangles do not overlap).
    jaw_rects: list[BEVRect] = []
    if jaw_low > 0:
        jaw_rects.append(BEVRect(0, 0, width_px, jaw_low, opacity=0.5))
    if jaw_high < height_px:
        jaw_rects.append(BEVRect(0, jaw_high, width_px, height_px, opacity=0.5))
    if jaw_high > jaw_low:
        if x_low > 0:
            jaw_rects.append(BEVRect(0, jaw_low, x_low, jaw_high, opacity=0.5))
        if x_high < width_px:
            jaw_rects.append(BEVRect(x_high, jaw_low, width_px, jaw_high, opacity=0.5))

    # Apply the jaws to the aperture.
    img[:jaw_low, :] = 0.0
    img[jaw_high:, :] = 0.0
    img[:, :x_low] = 0.0
    img[:, x_high:] = 0.0

    # Leaf blockers are closed regions (outside the aperture) inside the jaw opening.
    for x1, x2, y1, y2 in open_bands:
        if y2 <= jaw_low or y1 >= jaw_high or x_high <= x_low:
            continue
        yy1 = max(y1, jaw_low)
        yy2 = min(y2, jaw_high)
        left_edge = _clamp(x1, x_low, x_high)
        right_edge = _clamp(x2, x_low, x_high)
        if left_edge > x_low:
            leaf_rects.append(BEVRect(x_low, yy1, left_edge, yy2, opacity=0.45))
        if right_edge < x_high:
            leaf_rects.append(BEVRect(right_edge, yy1, x_high, yy2, opacity=0.45))

    return img, leaf_rects, jaw_rects


def mask_bounding_box(mask: np.ndarray) -> tuple[int, int, int, int, int, int] | None:
    """Return the inclusive-exclusive bounding box ``(x0, x1, y0, y1, z0, z1)`` of a mask.

    Args:
        mask: Mask of shape ``(X, Y, Z)``; non-zero is inside.

    Returns:
        tuple | None: The box, or None for an empty mask.
    """
    mask = np.asarray(mask) != 0
    xs = np.flatnonzero(mask.any(axis=(1, 2)))
    if xs.size == 0:
        return None
    ys = np.flatnonzero(mask.any(axis=(0, 2)))
    zs = np.flatnonzero(mask.any(axis=(0, 1)))
    return int(xs[0]), int(xs[-1]) + 1, int(ys[0]), int(ys[-1]) + 1, int(zs[0]), int(zs[-1]) + 1


def project_mask_any(
    mask: np.ndarray,
    spacing_mm: np.ndarray,
    gantry_angle_deg: float,
    out_cols: int,
    mm_per_px: float,
    center_vox_xy: tuple[float, float],
    bbox: tuple[int, int, int, int, int, int] | None = None,
) -> np.ndarray:
    """Beam's-eye projection of a binary mask: is any mask voxel on each ray?

    Rays run parallel to the beam direction of the given gantry angle, one per output column,
    spaced ``mm_per_px`` apart perpendicular to the beam and centred on ``center_vox_xy``; every
    slice of the mask is projected separately. Geometry follows IEC 61217 for a head-first supine
    patient in DICOM LPS: the beam travels along ``(-sin g, cos g)`` (gantry 0 = anterior to
    posterior, 90 = from the patient's left) and the beam's-eye x-axis (MLC leaf travel, bank B
    positive) is ``(cos g, sin g)``. Only the mask's bounding box is traversed and only the
    columns and ray samples that can reach it are evaluated, all as booleans, so a small structure
    in a large native CT volume costs milliseconds. Ray samples are spaced one in-plane voxel apart
    and take the nearest voxel; samples outside the volume count as empty.

    Args:
        mask: Mask of shape ``(X, Y, Z)``; non-zero is inside.
        spacing_mm: Voxel size in mm per axis (at least X and Y).
        gantry_angle_deg: IEC gantry angle in degrees.
        out_cols: Number of output columns.
        mm_per_px: Column spacing in mm.
        center_vox_xy: Beam-axis position ``(cx, cy)`` in voxel coordinates.
        bbox: Precomputed :func:`mask_bounding_box` of ``mask`` (callers projecting the same
            mask at many angles pass it to skip the full-volume scan); computed if None.

    Returns:
        np.ndarray: Boolean projection of shape ``(Z, out_cols)``.
    """
    mask = np.asarray(mask)
    if mask.dtype != bool:
        mask = mask != 0
    nx, ny, nz = mask.shape
    out = np.zeros((nz, out_cols), dtype=bool)
    if bbox is None:
        bbox = mask_bounding_box(mask)
    if bbox is None:
        return out
    x0, x1, y0, y1, z0, z1 = bbox
    crop = mask[x0:x1, y0:y1, z0:z1]

    sx, sy = float(spacing_mm[0]), float(spacing_mm[1])
    cx, cy = float(center_vox_xy[0]), float(center_vox_xy[1])
    # Negated angle: the sampling map below then uses beam (-sin g, cos g) and x-axis
    # (cos g, sin g), i.e. IEC 61217 for a head-first supine patient in LPS.
    theta = np.deg2rad(-gantry_angle_deg)
    cos_t, sin_t = float(np.cos(theta)), float(np.sin(theta))

    # Bounding-box corners (voxel edges) in mm relative to the beam axis, expressed in beam
    # coordinates: t along the beam, p perpendicular (inverse of the sampling map below).
    bx = (np.array([x0 - 0.5, x1 - 0.5]) - cx) * sx
    by = (np.array([y0 - 0.5, y1 - 0.5]) - cy) * sy
    corner_x, corner_y = np.meshgrid(bx, by)
    t_corner = corner_x * sin_t + corner_y * cos_t
    p_corner = corner_x * cos_t - corner_y * sin_t

    perp_mm = (np.arange(out_cols) - out_cols * 0.5) * mm_per_px
    cols = np.flatnonzero(
        (perp_mm >= p_corner.min() - mm_per_px) & (perp_mm <= p_corner.max() + mm_per_px)
    )
    if cols.size == 0:
        return out
    step = min(sx, sy)
    # Sample grid anchored at the beam axis (t = k * step), so the result does not depend on
    # where the bounding box starts.
    k0, k1 = int(np.floor(t_corner.min() / step)), int(np.ceil(t_corner.max() / step))
    t_mm = np.arange(k0, k1 + 1) * step

    p = perp_mm[cols][:, None]
    t = t_mm[None, :]
    xi = np.rint((p * cos_t + t * sin_t) / sx + cx).astype(np.int64) - x0
    yi = np.rint((-p * sin_t + t * cos_t) / sy + cy).astype(np.int64) - y0
    valid = (xi >= 0) & (xi < x1 - x0) & (yi >= 0) & (yi < y1 - y0)
    hits = crop[np.clip(xi, 0, x1 - x0 - 1), np.clip(yi, 0, y1 - y0 - 1), :]
    hits &= valid[:, :, None]
    out[z0:z1, cols] = hits.any(axis=1).T
    return out
