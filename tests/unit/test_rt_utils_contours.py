"""Unit tests for degenerate-contour repair in ``rt_utils.image_helper.find_mask_contours``.

OpenCV compresses an isolated single foreground pixel to a *one-point* contour, which is a
degenerate, zero-area DICOM contour. ``find_mask_contours`` replaces any sub-3-point contour
with a small pixel-footprint square, so the emitted contour is a valid closed polygon that
re-rasterises (the read-back path rounds each vertex, then ``fillPoly``) to exactly the same
pixel(s).
"""

import cv2 as cv
import numpy as np

from pyconvert.rt_utils.image_helper import find_mask_contours


def _shoelace_area(points: list) -> float:
    """Absolute polygon area from its vertices (proves the contour is not degenerate)."""
    array = np.asarray(points, dtype="float64")
    x, y = array[:, 0], array[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def _reload_mask(contours: list, shape: tuple[int, int]) -> np.ndarray:
    """Re-rasterise contours exactly as the read-back path does: round vertices, then fillPoly."""
    mask = np.zeros(shape, np.uint8)
    for contour in contours:
        polygon = np.around(np.asarray(contour, dtype="float64")).astype(np.int32)
        cv.fillPoly(mask, [polygon], 1)
    return mask.astype(bool)


def _mask_with(pixels: set[tuple[int, int]], shape=(12, 12)) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    for row, col in pixels:
        mask[row, col] = 1
    return mask


def test_single_pixel_is_not_a_degenerate_contour():
    mask = _mask_with({(5, 5)})
    contours, _ = find_mask_contours(mask, approximate_contours=True)
    assert len(contours) == 1
    assert len(contours[0]) >= 3  # no longer a single point
    assert _shoelace_area(contours[0]) > 0.0  # it encloses real area


def test_single_pixel_round_trips_exactly():
    mask = _mask_with({(5, 5)})
    contours, _ = find_mask_contours(mask, approximate_contours=True)
    np.testing.assert_array_equal(_reload_mask(contours, mask.shape), mask.astype(bool))


def test_axis_aligned_sliver_round_trips_exactly():
    for sliver in ({(5, 5), (5, 6)}, {(5, 5), (6, 5)}, {(4, 7), (5, 7), (6, 7)}):
        mask = _mask_with(sliver)
        contours, _ = find_mask_contours(mask, approximate_contours=True)
        for contour in contours:
            assert len(contour) >= 3
        np.testing.assert_array_equal(
            _reload_mask(contours, mask.shape), mask.astype(bool), err_msg=str(sliver)
        )


def test_separated_pixels_each_repaired_and_round_trip():
    # Two non-touching pixels come back as two contours, each repaired independently.
    mask = _mask_with({(3, 3), (8, 9)})
    contours, _ = find_mask_contours(mask, approximate_contours=True)
    assert len(contours) == 2
    for contour in contours:
        assert len(contour) >= 3
    np.testing.assert_array_equal(_reload_mask(contours, mask.shape), mask.astype(bool))


def test_normal_blob_is_unaffected():
    # A solid multi-pixel region already yields a valid polygon and must round-trip exactly.
    mask = np.zeros((12, 12), np.uint8)
    mask[3:8, 4:9] = 1
    contours, _ = find_mask_contours(mask, approximate_contours=True)
    assert len(contours) == 1 and len(contours[0]) >= 3
    np.testing.assert_array_equal(_reload_mask(contours, mask.shape), mask.astype(bool))
