"""Unit tests for ``nifti_affine_to_lps``, the inverse of ``create_nifti_affine``.

Tests:
- Pipeline-written affines convert back to the original LPS voxel size and origin, no flip.
- A reversed axis (NIfTI from other software) is reported for flipping, with the origin moved
  to the other end so it again names the lowest-coordinate voxel.
- Oblique affines are rejected.
"""

import numpy as np
import pytest

from pyconvert.utils.geometry import create_nifti_affine, nifti_affine_to_lps


def test_inverse_of_create_nifti_affine():
    """LPS -> NIfTI -> LPS reproduces voxel size and origin exactly, without flipping."""
    voxel_size = np.array([0.977, 0.977, 2.0])
    origin = np.array([-249.51, -478.01, -509.2])
    size, back, flips = nifti_affine_to_lps(create_nifti_affine(voxel_size, origin), (4, 5, 6))
    assert flips == ()
    np.testing.assert_array_equal(size, voxel_size)
    np.testing.assert_array_equal(back, origin)


def test_reversed_axis_is_flipped_and_origin_moved():
    """A RAS affine with +X (data stored right-to-left in LPS terms) is flipped along X."""
    affine = np.diag([2.0, -1.0, 3.0, 1.0])  # LPS X spacing -2: axis 0 runs backwards
    affine[:3, 3] = [-10.0, 20.0, 30.0]  # RAS translation = LPS origin (10, -20, 30)
    size, origin, flips = nifti_affine_to_lps(affine, (4, 5, 6))
    assert flips == (0,)
    np.testing.assert_array_equal(size, [2.0, 1.0, 3.0])
    np.testing.assert_array_equal(origin, [10.0 - 3 * 2.0, -20.0, 30.0])


def test_oblique_affine_is_rejected():
    """Rotated (oblique) NIfTI geometry is not supported and must not be silently misread."""
    affine = np.eye(4)
    affine[0, 1] = 0.5
    with pytest.raises(ValueError, match="axis-aligned"):
        nifti_affine_to_lps(affine, (2, 2, 2))
