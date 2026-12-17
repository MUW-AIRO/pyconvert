"""Tests for ``project_mask_any``, the boolean beam's-eye projection of structure masks.

Tests:
- Matches a brute-force reference that samples the whole volume, for several gantry angles,
  including a structure far from the beam axis and one touching the volume edge.
- An empty mask projects to nothing; a box projects to its expected width at 0 and 90 degrees.
- Directions follow IEC 61217 (head-first supine, LPS): at gantry 0 the patient's left is +x,
  at 90 (beam from the left) posterior is +x, at 270 anterior is +x.
- A small structure in a native-size CT volume projects quickly.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from pyconvert.visualizer.bev.bev_geometry import mask_bounding_box, project_mask_any


def _reference(mask, spacing, angle, out_cols, mm_per_px, center):
    """Same sampling over the full volume, without bounding-box shortcuts."""
    nx, ny, nz = mask.shape
    sx, sy = spacing[:2]
    th = np.deg2rad(-angle)  # same IEC convention as the implementation
    c, s = np.cos(th), np.sin(th)
    half = 0.5 * np.hypot(nx * sx, ny * sy) + max(abs(center[0]) * sx, abs(center[1]) * sy) + 10
    step = min(sx, sy)
    k = int(np.ceil(2 * half / step))
    t = (np.arange(-k, k + 1) * step)[None, :]  # grid anchored at the beam axis
    p = ((np.arange(out_cols) - out_cols * 0.5) * mm_per_px)[:, None]
    xi = np.rint((p * c + t * s) / sx + center[0]).astype(int)
    yi = np.rint((-p * s + t * c) / sy + center[1]).astype(int)
    valid = (xi >= 0) & (xi < nx) & (yi >= 0) & (yi < ny)
    hits = mask[np.clip(xi, 0, nx - 1), np.clip(yi, 0, ny - 1), :] & valid[:, :, None]
    return hits.any(axis=1).T


@pytest.mark.parametrize("angle", [0.0, 37.5, 90.0, 181.0, 270.0])
def test_matches_full_volume_reference(angle):
    """Bounding-box projection equals sampling the whole volume."""
    mask = np.zeros((60, 50, 8), dtype=bool)
    mask[20:28, 15:30, 2:5] = True  # near the axis
    mask[50:60, 0:6, 6:8] = True  # far off-axis, touching the volume edge
    spacing = np.array([1.2, 0.9, 2.0])
    center = (25.0, 22.0)
    got = project_mask_any(mask, spacing, angle, out_cols=120, mm_per_px=1.0, center_vox_xy=center)
    ref = _reference(mask, spacing, angle, 120, 1.0, center)
    np.testing.assert_array_equal(got, ref)


def test_empty_and_box_widths():
    """Empty masks give nothing; a 10 x 20 mm box is 10 mm wide at 0 deg and 20 mm at 90 deg."""
    mask = np.zeros((40, 40, 3), dtype=bool)
    assert not project_mask_any(mask, np.ones(3), 0.0, 64, 1.0, (20.0, 20.0)).any()
    mask[15:25, 10:30, 1] = True  # 10 voxels in X, 20 in Y, 1 mm voxels
    at0 = project_mask_any(mask, np.ones(3), 0.0, 64, 1.0, (20.0, 20.0))
    at90 = project_mask_any(mask, np.ones(3), 90.0, 64, 1.0, (20.0, 20.0))
    assert at0[1].sum() in (10, 11) and at90[1].sum() in (20, 21)
    assert not at0[0].any() and not at0[2].any()


def test_small_structure_in_native_volume_is_fast():
    """A prostate-sized structure in a 512 x 512 x 266 CT grid projects well under a second."""
    mask = np.zeros((512, 512, 266), dtype=bool)
    mask[240:280, 250:290, 120:150] = True
    t0 = time.perf_counter()
    for angle in (0.0, 90.0, 210.0):
        project_mask_any(mask, np.array([0.977, 0.977, 2.0]), angle, 400, 1.0, (256.0, 256.0))
    assert time.perf_counter() - t0 < 3.0


def test_precomputed_bounding_box_gives_same_projection():
    """Passing the cached bounding box changes nothing but the cost."""
    mask = np.zeros((40, 40, 4), dtype=bool)
    mask[5:15, 20:35, 1:3] = True
    assert mask_bounding_box(mask) == (5, 15, 20, 35, 1, 3)
    assert mask_bounding_box(np.zeros((3, 3, 3))) is None
    args = (mask, np.ones(3), 30.0, 64, 1.0, (20.0, 20.0))
    np.testing.assert_array_equal(
        project_mask_any(*args), project_mask_any(*args, bbox=mask_bounding_box(mask))
    )


def test_projection_directions_follow_iec():
    """A voxel left of / posterior to the isocentre lands on the IEC side of the BEV x-axis."""
    spacing = np.ones(3)
    centre = (50.0, 50.0)

    def column(offset_xy, angle):
        mask = np.zeros((101, 101, 1), dtype=bool)
        mask[50 + offset_xy[0], 50 + offset_xy[1], 0] = True
        cols = np.flatnonzero(project_mask_any(mask, spacing, angle, 101, 1.0, centre)[0])
        return float(cols.mean()) - 50.5  # mm along the BEV x-axis (+ = bank B side)

    left, posterior = (20, 0), (0, 20)  # LPS: +X = patient left, +Y = posterior
    assert column(left, 0.0) > 15  # gantry 0: patient left is +x
    assert abs(column(left, 90.0)) < 2  # gantry 90: left lies on the beam axis
    assert column(posterior, 90.0) > 15  # gantry 90 (from the left): posterior is +x
    assert column(posterior, 270.0) < -15  # gantry 270: posterior is -x
    assert column(left, 180.0) < -15  # gantry 180: patient left is -x
