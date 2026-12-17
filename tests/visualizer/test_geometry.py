"""Tests of the viewer's slice extraction and iso-contours (scikit-image: viewer extra)."""

import numpy as np
import pytest

pytest.importorskip("skimage", exc_type=ImportError)  # viewer extra

from pyconvert.visualizer.geometry import extract_contours, extract_slice  # noqa: E402


def test_extract_slice_planes_have_expected_shapes():
    vol = np.zeros((10, 20, 30), dtype=np.float32)
    assert extract_slice(vol, "sagittal", 5).shape == (30, 20)
    assert extract_slice(vol, "coronal", 10).shape == (30, 10)
    assert extract_slice(vol, "axial", 15).shape == (20, 10)


def test_extract_contours_returns_non_empty_for_binary_blob():
    m = np.zeros((64, 64), dtype=np.uint8)
    m[20:40, 24:50] = 1
    contours = extract_contours(m)
    assert len(contours) > 0
    assert contours[0].shape[1] == 2
