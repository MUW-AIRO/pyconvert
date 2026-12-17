"""Unit tests for the vendored ``rt_utils.utils.ROIData`` color validation.

An out-of-range or non-numeric RGB element must raise ``ValueError`` with the
standard message, and a valid color must construct without error. Error chaining
of the hex-color and RTSTRUCT save failures is checked too.
"""

from unittest.mock import MagicMock

import pytest

from pyconvert.rt_utils.rtstruct import RTSTRUCT
from pyconvert.rt_utils.utils import ROIData


def _roidata(color):
    """Construct an ROIData with the given color (triggers validate_color)."""
    return ROIData(
        mask="mask",
        color=color,
        number=1,
        name="PTV",
        frame_of_reference_uid=1,
    )


def test_valid_rgb_color_constructs():
    """An in-range [R, G, B] color validates and is preserved."""
    roi = _roidata([0, 128, 255])
    assert roi.color == [0, 128, 255]


def test_out_of_range_color_raises_value_error():
    """An out-of-range channel raises ValueError with the standard message."""
    with pytest.raises(ValueError, match="is an invalid color for an ROI"):
        _roidata([300, 0, 0])


def test_negative_channel_raises_value_error():
    """A negative channel is out of range and raises ValueError."""
    with pytest.raises(ValueError, match="is an invalid color for an ROI"):
        _roidata([-1, 0, 0])


def test_non_numeric_channel_raises_value_error():
    """A non-numeric channel raises ValueError."""
    with pytest.raises(ValueError, match="is an invalid color for an ROI"):
        _roidata([0, 0, "zz"])


def test_malformed_hex_color_raises_value_error_chained():
    """A malformed hex string raises ValueError chained from the parse error."""
    with pytest.raises(ValueError, match="is an invalid color for an ROI") as excinfo:
        _roidata("#zzzzzz")
    # The underlying int-parse failure is preserved as the cause.
    assert excinfo.value.__cause__ is not None


def test_rtstruct_save_wraps_oserror_with_cause(tmp_path):
    """A write failure raises Exception chained from the OSError."""
    rt = RTSTRUCT.__new__(RTSTRUCT)
    rt.ds = MagicMock()
    rt.ds.save_as.side_effect = OSError("disk full")

    with pytest.raises(Exception, match="Cannot write to file path") as excinfo:
        rt.save(str(tmp_path / "out"))

    assert isinstance(excinfo.value.__cause__, OSError)
