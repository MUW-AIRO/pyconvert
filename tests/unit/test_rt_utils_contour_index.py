"""Unit tests for contour indexing and RTSTRUCT series reference validation."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pytest
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence

from pyconvert.rt_utils.image_helper import (
    create_series_mask_from_contour_sequence,
    get_slice_contour_data,
    index_contour_data_by_slice,
)
from pyconvert.rt_utils.rtstruct_builder import RTSTRUCTBuilder


def _make_slice(sop_uid: str, z: float, rows: int = 8, cols: int = 8) -> Dataset:
    ds = Dataset()
    ds.SOPInstanceUID = sop_uid
    ds.Rows = rows
    ds.Columns = cols
    ds.PixelSpacing = [1.0, 1.0]
    ds.ImagePositionPatient = [0.0, 0.0, z]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    return ds


def _make_contour(sop_uids: list[str], coords: list[float]) -> Dataset:
    contour = Dataset()
    contour.ContourData = coords
    contour.ContourImageSequence = Sequence([_ref_image(uid) for uid in sop_uids])
    return contour


def _ref_image(sop_uid: str) -> Dataset:
    item = Dataset()
    item.ReferencedSOPInstanceUID = sop_uid
    return item


def _make_rtstruct_with_refs(sop_uids: list[str], include_study: bool = True) -> Dataset:
    ds = Dataset()
    ref_for = Dataset()
    if include_study:
        ref_series = Dataset()
        ref_series.ContourImageSequence = Sequence([_ref_image(uid) for uid in sop_uids])
        ref_study = Dataset()
        ref_study.RTReferencedSeriesSequence = Sequence([ref_series])
        ref_for.RTReferencedStudySequence = Sequence([ref_study])
    ds.ReferencedFrameOfReferenceSequence = Sequence([ref_for])
    return ds


def test_index_contour_data_by_slice_empty() -> None:
    assert index_contour_data_by_slice(Sequence([])) == {}


def test_index_contour_data_by_slice_preserves_order_and_matches_get_slice() -> None:
    s1 = _make_slice("1.2.3.1", 0.0)
    s2 = _make_slice("1.2.3.2", 1.0)
    s3 = _make_slice("1.2.3.3", 2.0)

    c1 = _make_contour(["1.2.3.1", "1.2.3.2"], [1.0, 1.0, 0.0, 4.0, 1.0, 0.0, 4.0, 4.0, 0.0])
    c2 = _make_contour(["1.2.3.1"], [2.0, 2.0, 0.0, 3.0, 2.0, 0.0, 3.0, 3.0, 0.0])
    c3 = _make_contour(["1.2.3.2", "1.2.3.2"], [1.0, 1.0, 1.0, 5.0, 1.0, 1.0, 5.0, 5.0, 1.0])

    contour_seq = Sequence([c1, c2, c3])
    indexed = index_contour_data_by_slice(contour_seq)

    for s in (s1, s2, s3):
        expected = get_slice_contour_data(s, contour_seq)
        assert indexed.get(s.SOPInstanceUID, []) == expected

    # Contours missing ContourImageSequence / ReferencedSOPInstanceUID should be ignored safely
    c_no_seq = Dataset()
    c_no_seq.ContourData = [0.0, 0.0, 0.0]
    c_no_uid = Dataset()
    c_no_uid.ContourData = [0.0, 0.0, 0.0]
    c_no_uid.ContourImageSequence = Sequence([Dataset()])
    assert index_contour_data_by_slice(Sequence([c_no_seq, c_no_uid])) == {}


def test_create_series_mask_matches_get_slice_contour_data() -> None:
    series = [_make_slice("1.2.3.1", 0.0), _make_slice("1.2.3.2", 1.0)]
    contour_seq = Sequence(
        [
            _make_contour(
                ["1.2.3.1"], [1.0, 1.0, 0.0, 5.0, 1.0, 0.0, 5.0, 5.0, 0.0, 1.0, 5.0, 0.0]
            ),
            _make_contour(
                ["1.2.3.2"], [2.0, 2.0, 1.0, 6.0, 2.0, 1.0, 6.0, 6.0, 1.0, 2.0, 6.0, 1.0]
            ),
        ]
    )
    mask = create_series_mask_from_contour_sequence(series, contour_seq)
    assert mask.shape == (8, 8, 2)
    assert mask[:, :, 0].any()
    assert mask[:, :, 1].any()


def test_validate_rtstruct_series_references_valid() -> None:
    series = [_make_slice("1.2.3.1", 0.0), _make_slice("1.2.3.2", 1.0)]
    ds = _make_rtstruct_with_refs(["1.2.3.1", "1.2.3.2"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        RTSTRUCTBuilder.validate_rtstruct_series_references(ds, series, warn_only=False)
    assert caught == []


def test_validate_rtstruct_series_references_no_study_sequence() -> None:
    series = [_make_slice("1.2.3.1", 0.0)]
    ds = _make_rtstruct_with_refs([], include_study=False)
    RTSTRUCTBuilder.validate_rtstruct_series_references(ds, series, warn_only=False)


def test_validate_rtstruct_series_references_missing_raises_and_warns() -> None:
    series = [_make_slice("1.2.3.1", 0.0)]
    ds = _make_rtstruct_with_refs(["1.2.3.1", "1.2.3.999"])
    expected_msg = (
        "Loaded RTSTRUCT references image(s) that are not contained in input series data. "
        "Problematic image has SOP Instance Id: 1.2.3.999"
    )

    with pytest.raises(Exception, match=re.escape(expected_msg)):
        RTSTRUCTBuilder.validate_rtstruct_series_references(ds, series, warn_only=False)

    with pytest.warns(UserWarning, match=re.escape(expected_msg)):
        RTSTRUCTBuilder.validate_rtstruct_series_references(ds, series, warn_only=True)


def test_mask_bit_identity_on_example_data() -> None:
    """Verify create_series_mask_from_contour_sequence matches per-slice get_slice_contour_data.

    Runs on the MrAlderson phantom.
    """
    from pydicom import dcmread

    from pyconvert.rt_utils.image_helper import (
        create_empty_series_mask,
        get_patient_to_pixel_transformation_matrix,
        get_slice_mask_from_slice_contour_data,
        load_sorted_image_series,
    )

    case_dir = (
        Path(__file__).resolve().parents[1] / "example_data" / "dicom" / "MrAlderson" / "Case1"
    )
    rtstruct_files = sorted(case_dir.glob("RS*.dcm"))
    assert rtstruct_files
    ds = dcmread(rtstruct_files[0])
    series_uid = (
        ds.ReferencedFrameOfReferenceSequence[0]
        .RTReferencedStudySequence[0]
        .RTReferencedSeriesSequence[0]
        .SeriesInstanceUID
    )
    series_data = load_sorted_image_series(str(case_dir), series_uid)
    transform = get_patient_to_pixel_transformation_matrix(series_data)

    for roi_contour in ds.ROIContourSequence:
        contour_seq = getattr(roi_contour, "ContourSequence", None)
        if not contour_seq:
            continue
        fast_mask = create_series_mask_from_contour_sequence(series_data, contour_seq)
        slow_mask = create_empty_series_mask(series_data)
        for i, series_slice in enumerate(series_data):
            slice_contours = get_slice_contour_data(series_slice, contour_seq)
            if slice_contours:
                slow_mask[:, :, i] = get_slice_mask_from_slice_contour_data(
                    series_slice, slice_contours, transform
                )
        np.testing.assert_array_equal(fast_mask, slow_mask)
