from __future__ import annotations

import re
from typing import Literal

import numpy as np
from skimage import measure

Plane = Literal["axial", "sagittal", "coronal"]


def plane_to_axis(plane: Plane) -> int:
    """Return the NumPy array axis index corresponding to the given anatomical plane.

    Args:
        plane: One of ``"axial"``, ``"sagittal"``, or ``"coronal"``.

    Returns:
        Axis index: 0 for sagittal, 1 for coronal, 2 for axial.
    """
    if plane == "sagittal":
        return 0
    if plane == "coronal":
        return 1
    return 2


def extract_slice(volume: np.ndarray, plane: Plane, index: int) -> np.ndarray:
    """Extract and transpose a 2-D slice from a 3-D volume along the specified anatomical plane.

    Args:
        volume: 3-D array with shape ``(X, Y, Z)``.
        plane: Anatomical plane to slice along.
        index: Slice index along the corresponding axis.

    Returns:
        A 2-D array suitable for display (transposed so rows are the in-plane vertical axis).
    """
    if plane == "sagittal":
        return volume[index, :, :].T
    if plane == "coronal":
        return volume[:, index, :].T
    return volume[:, :, index].T


def robust_window(
    image2d: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.0
) -> tuple[float, float]:
    """Compute a percentile-based display window, ignoring non-finite values.

    Args:
        image2d: 2-D image array.
        low_pct: Lower percentile for the window minimum.
        high_pct: Upper percentile for the window maximum.

    Returns:
        ``(lo, hi)`` window bounds; ``hi`` is always strictly greater than ``lo``.
    """
    finite = np.isfinite(image2d)
    if not np.any(finite):
        return 0.0, 1.0
    lo = float(np.nanpercentile(image2d[finite], low_pct))
    hi = float(np.nanpercentile(image2d[finite], high_pct))
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi


def normalize_to_uint8(image2d: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Clip and linearly scale a 2-D image to the ``[0, 255]`` uint8 range.

    Args:
        image2d: Input image array.
        lo: Value mapped to 0.
        hi: Value mapped to 255.

    Returns:
        uint8 array of the same shape as ``image2d``.
    """
    clipped = np.clip(image2d, lo, hi)
    norm = (clipped - lo) / (hi - lo)
    return (norm * 255.0).astype(np.uint8)


def extract_contours(mask2d: np.ndarray, level: float = 0.5) -> list[np.ndarray]:
    """Return iso-contours of a binary 2-D mask as a list of float32 coordinate arrays.

    Args:
        mask2d: Binary 2-D mask (values > 0 are foreground).
        level: Iso-level passed to ``skimage.measure.find_contours``.

    Returns:
        List of ``(N, 2)`` float32 arrays in ``(row, col)`` order; empty list when no
        foreground pixels exist.
    """
    if mask2d.size == 0 or np.max(mask2d) <= 0:
        return []
    return [
        np.asarray(c, dtype=np.float32)
        for c in measure.find_contours(mask2d.astype(np.float32), level=level)
    ]


_UID_SUFFIX = re.compile(r"_\d+(?:\.\d+)+$")


def display_roi_name(name: str) -> str:
    """Return an ROI name for display, without a trailing ``_<UID>`` file suffix.

    Names read from pipeline output files carry the RTSTRUCT SOP Instance UID
    (``Bladder_1.2.752...``); only that suffix is removed, so names that contain underscores
    themselves (``Femur_Head_L``, ``zRectum~_W``) stay distinguishable.

    Args:
        name: ROI name, possibly with a UID suffix.

    Returns:
        str: The name without the UID suffix.
    """
    return _UID_SUFFIX.sub("", name)


def cumulative_dvh(sorted_doses: np.ndarray, dose_bins: np.ndarray) -> np.ndarray:
    """Cumulative DVH: percentage of voxels receiving at least each bin dose.

    Args:
        sorted_doses: Dose values of the structure's voxels, sorted ascending.
        dose_bins: Dose levels to evaluate.

    Returns:
        np.ndarray: ``100 * #(dose >= d) / n`` for every ``d`` in ``dose_bins``.
    """
    n = sorted_doses.size
    if n == 0:
        return np.zeros(len(dose_bins), dtype=np.float64)
    at_least = n - np.searchsorted(sorted_doses, dose_bins, side="left")
    return 100.0 * at_least / n
