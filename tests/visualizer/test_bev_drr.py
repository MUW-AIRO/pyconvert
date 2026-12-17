"""Tests for the beam's-eye DRR: restricting the projection to the displayed slices.

Tests:
- The DRR equals one computed over all slices and then cropped, with and without a
  precomputed attenuation volume, including slices beyond the volume.
"""

import numpy as np
import pytest

pytest.importorskip("PySide6")

from pyconvert.visualizer.bev.bev_view import (  # noqa: E402
    _beam_gather,
    _ct_attenuation,
    _iso_voxel_center,
    _render_drr,
)
from pyconvert.visualizer.models import Volume3D  # noqa: E402


def _drr_all_slices(volume, width_px, height_px, angle, iso):
    """Reference: project every slice, then pick the displayed rows."""
    att = _ct_attenuation(volume)
    sz = float(abs(volume.spacing_mm[2]))
    cx, cy, cz = _iso_voxel_center(volume, iso)
    full = _beam_gather(att, np.asarray(volume.spacing_mm), angle, width_px, 1.0, (cx, cy))
    rows = (np.arange(height_px, dtype=np.float32) - height_px * 0.5) / sz
    z = np.clip((cz + rows).astype(np.int32), 0, att.shape[2] - 1)
    out = full[z, :].astype(np.float32)
    lo, hi = np.percentile(out, [5, 95])
    hi = hi if hi > lo else lo + 1.0
    return np.clip((out - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("height_px", [12, 80])  # 80 rows reach beyond the 30 slices
def test_drr_matches_all_slice_projection(height_px):
    """Projecting only the shown slices gives the same image as projecting all of them."""
    rng = np.random.default_rng(2)
    data = rng.integers(-1000, 1500, size=(48, 40, 30)).astype(np.float32)
    volume = Volume3D(
        data=data,
        spacing_mm=np.array([1.0, 1.2, 2.0], dtype=np.float32),
        origin_mm=np.array([-20.0, -25.0, -30.0], dtype=np.float32),
        name="CT",
    )
    iso = (2.0, 1.0, 0.0)
    expected = _drr_all_slices(volume, 64, height_px, 35.0, iso)
    np.testing.assert_array_equal(
        _render_drr(volume, 64, height_px, 35.0, isocenter_mm=iso), expected
    )
    np.testing.assert_array_equal(
        _render_drr(
            volume, 64, height_px, 35.0, isocenter_mm=iso, attenuation=_ct_attenuation(volume)
        ),
        expected,
    )
