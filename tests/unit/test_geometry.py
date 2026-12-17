import math
from types import SimpleNamespace

import pytest

from pyconvert.utils.geometry import (
    compute_uniform_slice_spacing,
    validate_axial_orientation,
    validate_series_slices,
)


def test_validate_axial_orientation_accepts_identity():
    # Contract: returns None (does not raise) for a standard axial orientation.
    result = validate_axial_orientation([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], context="axial")
    assert result is None


def test_validate_axial_orientation_accepts_within_tolerance():
    # Tiny floating point noise should not trip the check; still returns None (no raise).
    result = validate_axial_orientation([1.0, 1e-9, 0.0, 0.0, 1.0, -1e-9], context="near-axial")
    assert result is None


def test_validate_axial_orientation_rejects_gantry_tilt():
    theta = math.radians(15)
    tilted = [1.0, 0.0, 0.0, 0.0, math.cos(theta), math.sin(theta)]

    with pytest.raises(ValueError, match="Non-axial ImageOrientationPatient"):
        validate_axial_orientation(tilted, context="tilted-series")


def test_validate_axial_orientation_rejects_axis_swap():
    # Sagittal/coronal-style orientation (rows along patient Z) is non-axial too.
    swapped = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0]

    with pytest.raises(ValueError, match="Non-axial ImageOrientationPatient"):
        validate_axial_orientation(swapped)


def test_validate_axial_orientation_error_includes_context():
    with pytest.raises(ValueError, match="some-series-uid"):
        validate_axial_orientation([0.0, 1.0, 0.0, 1.0, 0.0, 0.0], context="some-series-uid")


# --- compute_uniform_slice_spacing --------------------------------------------------


def test_compute_uniform_slice_spacing_returns_spacing_for_uniform_stack():
    assert compute_uniform_slice_spacing([-674.0, -672.0, -670.0, -668.0]) == 2.0


def test_compute_uniform_slice_spacing_is_signed_for_descending_stack():
    assert compute_uniform_slice_spacing([6.0, 4.0, 2.0, 0.0]) == -2.0


def test_compute_uniform_slice_spacing_uses_full_extent_not_first_gap():
    # A 1.25 mm series whose positions were written with one decimal: the first gap is
    # 1.2 mm, the true spacing is 1.25 mm. Rounding noise must neither raise nor leak in.
    spacing = compute_uniform_slice_spacing([0.0, 1.2, 2.5, 3.8, 5.0])
    assert spacing == pytest.approx(1.25)


def test_compute_uniform_slice_spacing_rejects_missing_slice():
    with pytest.raises(ValueError, match="Non-uniform slice spacing"):
        compute_uniform_slice_spacing([0.0, 2.0, 4.0, 8.0, 10.0], context="some-series-uid")


@pytest.mark.parametrize("positions", [[0.0, 2.0, 2.0, 4.0], [0.0, 4.0, 2.0, 6.0], [3.0, 3.0]])
def test_compute_uniform_slice_spacing_rejects_duplicate_or_unordered(positions):
    with pytest.raises(ValueError, match="Duplicate or out-of-order slice positions"):
        compute_uniform_slice_spacing(positions)


def test_compute_uniform_slice_spacing_requires_two_positions():
    with pytest.raises(ValueError, match="at least 2 slice positions"):
        compute_uniform_slice_spacing([1.0])


def test_compute_uniform_slice_spacing_error_includes_context():
    with pytest.raises(ValueError, match="some-series-uid"):
        compute_uniform_slice_spacing([0.0, 2.0, 6.0], context="some-series-uid")


# --- validate_series_slices: every slice on the first slice's in-plane grid ------------------

_AXIAL = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def _slices(count: int = 4, **changes_of_slice_2) -> list[SimpleNamespace]:
    """``count`` axial slices, 512 x 512, 0.98 mm pixels, 3 mm apart; slice 2 may differ."""
    slices = [
        SimpleNamespace(
            ImageOrientationPatient=list(_AXIAL),
            ImagePositionPatient=[-250.0, -260.0, 3.0 * index],
            PixelSpacing=[0.98, 0.98],
            Rows=512,
            Columns=512,
        )
        for index in range(count)
    ]
    for attribute, value in changes_of_slice_2.items():
        setattr(slices[2], attribute, value)
    return slices


def test_series_on_one_grid_passes():
    validate_series_slices(_slices(), context="series 1.2.3")


def test_empty_and_single_slice_series_pass():
    validate_series_slices([])
    validate_series_slices(_slices(1))


@pytest.mark.parametrize(
    ("changes", "attribute"),
    [
        ({"ImagePositionPatient": [-248.0, -260.0, 6.0]}, "in-plane position"),  # 2 mm in x
        ({"ImagePositionPatient": [-250.0, -258.5, 6.0]}, "in-plane position"),  # tilt-like y shift
        ({"PixelSpacing": [0.98, 1.0]}, "PixelSpacing"),
        ({"PixelSpacing": [0.976, 0.976]}, "PixelSpacing"),
        ({"Rows": 256}, "Rows"),
        ({"Columns": 511}, "Columns"),
    ],
)
def test_slice_that_differs_from_the_first_is_refused_naming_it(changes, attribute):
    with pytest.raises(ValueError, match="Slice 2 in series 1.2.3 differs from slice 0") as e:
        validate_series_slices(_slices(**changes), context="series 1.2.3")
    assert attribute in str(e.value)


def test_later_slice_that_is_not_axial_is_refused_although_the_first_is():
    """Every slice is checked, not only the first."""
    tilted = [1.0, 0.0, 0.0, 0.0, math.cos(math.radians(10)), -math.sin(math.radians(10))]

    with pytest.raises(ValueError, match="Non-axial ImageOrientationPatient") as e:
        validate_series_slices(_slices(ImageOrientationPatient=tilted), context="series 1.2.3")
    assert "slice 2 in series 1.2.3" in str(e.value)


@pytest.mark.parametrize(
    "changes",
    [
        {"ImagePositionPatient": [-250.0049, -259.9951, 6.0]},  # below 1 % of 0.98 mm
        {"PixelSpacing": [0.9805, 0.9795]},  # below 0.001 mm
        {"PixelSpacing": ["0.98", "0.98"]},  # DICOM decimal strings
    ],
)
def test_differences_of_rounding_only_pass(changes):
    validate_series_slices(_slices(**changes))
