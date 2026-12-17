"""Equivalence tests for the StructureSet geometry fast path.

``StructureSet.from_dicom`` reuses the geometry (and slice datasets) of a preloaded
referenced ``CT``/image handler when the RTSTRUCT references that exact series, and falls
back to re-reading the series from disk (``set_geometry_from_image_series``) otherwise.
These tests check that the fast path is geometrically identical to the slow path, is
taken only on a SeriesInstanceUID match, and copies rather than aliases the source
geometry. Run on the committed MrAlderson phantom.
"""

import copy
from pathlib import Path

import numpy as np
import pytest

from pyconvert.handlers.image import CT
from pyconvert.handlers.structure_set import StructureSet

CASE_DIR = Path(__file__).resolve().parents[1] / "example_data" / "dicom" / "MrAlderson" / "Case1"


@pytest.fixture(scope="module")
def ct_image() -> CT:
    """Load the phantom CT handler once for the module.

    Returns:
        The single ``CT`` handler of MrAlderson Case1.
    """
    images = CT.from_dicom(CASE_DIR)
    assert len(images) == 1
    return images[0]


def _record_slow_path(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Wrap ``set_geometry_from_image_series`` so each call is recorded.

    Args:
        monkeypatch: The pytest monkeypatch fixture.

    Returns:
        A list that receives the ``dicom_series_path`` of every slow-path call.
    """
    calls: list[Path] = []
    original = StructureSet.set_geometry_from_image_series

    def _wrapped(self: StructureSet, dicom_series_path: Path) -> None:
        calls.append(dicom_series_path)
        original(self, dicom_series_path)

    monkeypatch.setattr(StructureSet, "set_geometry_from_image_series", _wrapped)
    return calls


def test_fast_path_equals_slow_path(ct_image: CT, monkeypatch: pytest.MonkeyPatch) -> None:
    """Geometry and every rasterised mask are identical with and without the fast path."""
    calls = _record_slow_path(monkeypatch)
    (fast,) = StructureSet.from_dicom(CASE_DIR, referenced_image=ct_image)
    assert calls == []  # fast path taken
    (slow,) = StructureSet.from_dicom(CASE_DIR)
    assert calls == [CASE_DIR]  # slow path taken

    assert np.array_equal(fast.input_volume_size, slow.input_volume_size)
    assert np.array_equal(fast.input_voxel_size, slow.input_voxel_size)
    assert len(fast.image_positions) == len(slow.image_positions) > 0
    for p_fast, p_slow in zip(fast.image_positions, slow.image_positions, strict=True):
        assert np.array_equal(p_fast, p_slow)

    assert fast.structures.keys() == slow.structures.keys()
    assert len(fast.structures) > 0
    for key, s_fast in fast.structures.items():
        s_slow = slow.structures[key]
        assert s_fast.name == s_slow.name
        assert np.array_equal(s_fast.mask, s_slow.mask), s_fast.name


def test_fast_path_requires_matching_series_uid(
    ct_image: CT, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A referenced image from a different series falls back to the slow path."""
    other = copy.copy(ct_image)
    other.uid_set = copy.copy(ct_image.uid_set)
    other.uid_set.series_instance_uid = "1.2.826.0.1.3680043.2.1125.999"
    calls = _record_slow_path(monkeypatch)

    (handler,) = StructureSet.from_dicom(CASE_DIR, referenced_image=other)

    assert calls == [CASE_DIR]
    assert len(handler.image_positions) > 0


def test_fast_path_copies_geometry(ct_image: CT) -> None:
    """Mutating the handler's geometry does not change the source CT handler."""
    source_pos0 = ct_image.image_positions[0].copy()
    source_size = ct_image.input_volume_size.copy()
    source_voxel = ct_image.input_voxel_size.copy()

    (handler,) = StructureSet.from_dicom(CASE_DIR, referenced_image=ct_image)
    assert handler.image_positions[0] is not ct_image.image_positions[0]
    handler.image_positions[0][:] = handler.image_positions[0] + 1000.0
    handler.input_volume_size[:] = 0
    handler.input_voxel_size[:] = 0

    assert np.array_equal(ct_image.image_positions[0], source_pos0)
    assert np.array_equal(ct_image.input_volume_size, source_size)
    assert np.array_equal(ct_image.input_voxel_size, source_voxel)
