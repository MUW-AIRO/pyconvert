"""Unit tests for the CT series writer (``pyconvert.writers.gen_ct``).

Covers what the writer must not make up: HU values that do not fit the stored integer type are
refused instead of clipped, and the tube voltage (``KVP``) and the ``PatientPosition`` are the
values the handler carries or empty, never a default. Pixel and geometry fidelity of the full
reverse path is covered by ``tests/integration/test_reverse_ct_roundtrip.py``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pydicom
import pytest

from pyconvert.handlers.image import CT
from pyconvert.uid.set import UIDSet
from pyconvert.writers.gen_ct import _to_stored_values, create_ct_series_dicom


def _ct_handler(volume: np.ndarray, source_attributes: dict | None = None) -> CT:
    """A CT handler on its native grid holding ``volume`` (x, y, z) in HU."""
    ct = CT()
    ct.image_array = np.asarray(volume, dtype=np.float64)
    ct.input_volume_size = np.array(ct.image_array.shape, dtype=np.int32)
    ct.input_voxel_size = np.array([1.0, 1.0, 2.0])
    ct.image_positions = [np.array([0.0, 0.0, 2.0 * z]) for z in range(ct.image_array.shape[2])]
    ct.uid_set = UIDSet(sop_instance_uid="1.2.3.ct")
    ct.source_attributes = dict(source_attributes or {})
    ct.propagate_original()
    return ct


def _written_slices(folder: Path) -> list[pydicom.Dataset]:
    return [pydicom.dcmread(path) for path in sorted(folder.glob("*.dcm"))]


# --- Stored values: rounded, never clipped ------------------------------------------------


def test_to_stored_values_inverts_the_rescale_and_rounds():
    hu = np.array([-1000.0, -999.6, -999.4, 0.0, 3000.0])

    stored = _to_stored_values(hu, slope=1.0, intercept=-1024.0)

    assert stored.dtype == np.int16
    assert stored.tolist() == [24, 24, 25, 1024, 4024]


def test_to_stored_values_accepts_the_full_int16_range():
    hu = np.array([-32768.0, 32767.0])

    assert _to_stored_values(hu, slope=1.0, intercept=0.0).tolist() == [-32768, 32767]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_to_stored_values_refuses_non_finite_values(bad):
    hu = np.zeros((2, 2, 2))
    hu[1, 0, 1] = bad

    with pytest.raises(ValueError, match="1 non-finite value"):
        _to_stored_values(hu, slope=1.0, intercept=0.0)


@pytest.mark.parametrize("bad", [32768.0, 70000.0, -32769.0])
def test_to_stored_values_refuses_values_outside_int16_instead_of_clipping(bad):
    hu = np.zeros((2, 2, 2))
    hu[0, 0, 0] = bad
    hu[1, 1, 1] = bad

    with pytest.raises(ValueError, match="2 value.s. outside the storable range"):
        _to_stored_values(hu, slope=1.0, intercept=0.0)


def test_to_stored_values_judges_the_stored_value_not_the_hu():
    """HU 40000 does not fit with intercept 0, but does with the usual -1024 ... and slope 2."""
    hu = np.array([40000.0])

    with pytest.raises(ValueError, match="storable range"):
        _to_stored_values(hu, slope=1.0, intercept=0.0)
    assert _to_stored_values(hu, slope=2.0, intercept=-1024.0).tolist() == [20512]


def test_create_ct_series_writes_no_file_for_an_unstorable_ct(tmp_path):
    volume = np.zeros((3, 3, 2))
    volume[1, 1, 1] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        create_ct_series_dicom(_ct_handler(volume), output_dir=tmp_path)

    assert list(tmp_path.glob("*.dcm")) == []


# --- KVP: the carried value, or empty ------------------------------------------------------


def test_create_ct_series_writes_the_carried_kvp_on_every_slice(tmp_path):
    volume = np.arange(18, dtype=float).reshape(3, 3, 2)

    create_ct_series_dicom(_ct_handler(volume, {"KVP": 100.0}), output_dir=tmp_path)

    slices = _written_slices(tmp_path)
    assert len(slices) == 2
    assert [float(ds.KVP) for ds in slices] == [100.0, 100.0]
    # The pixel data is what went in (slope 1, intercept 0 for a handler built in memory).
    written = np.stack([ds.pixel_array for ds in slices]).transpose(2, 1, 0)
    assert np.array_equal(written, volume)


def test_create_ct_series_writes_an_empty_kvp_when_none_is_known(tmp_path):
    """KVP is Type 2: the tag is present and empty, not filled with a default."""
    create_ct_series_dicom(_ct_handler(np.zeros((3, 3, 2))), output_dir=tmp_path)

    for ds in _written_slices(tmp_path):
        assert "KVP" in ds
        assert ds.KVP is None


# --- PatientPosition: the carried value, or empty with a warning ---------------------------


@pytest.mark.parametrize("position", ["HFP", "FFS"])
def test_create_ct_series_writes_the_carried_patient_position(tmp_path, caplog, position):
    """A prone or feet-first scan is not relabelled head-first supine."""
    handler = _ct_handler(np.zeros((3, 3, 2)), {"PatientPosition": position})

    with caplog.at_level(logging.WARNING, logger="pyconvert.writers.gen_ct"):
        create_ct_series_dicom(handler, output_dir=tmp_path)

    assert [ds.PatientPosition for ds in _written_slices(tmp_path)] == [position, position]
    assert not [r for r in caplog.records if r.name == "pyconvert.writers.gen_ct"]


def test_create_ct_series_writes_an_empty_patient_position_with_a_warning(tmp_path, caplog):
    """Type 2C: present and empty when unknown; said once per series, not once per slice."""
    with caplog.at_level(logging.WARNING, logger="pyconvert.writers.gen_ct"):
        create_ct_series_dicom(_ct_handler(np.zeros((3, 3, 2))), output_dir=tmp_path)

    for ds in _written_slices(tmp_path):
        assert "PatientPosition" in ds
        assert ds.PatientPosition == ""
    warnings = [r for r in caplog.records if "PatientPosition" in r.getMessage()]
    assert len(warnings) == 1


# --- Series and study date --------------------------------------------------------------------


def _handler_from_a_source_series() -> CT:
    ct = _ct_handler(np.zeros((3, 3, 2)))
    ct.uid_set = UIDSet(
        sop_instance_uid="1.2.3.ct",
        series_instance_uid="1.2.3.source.series",
        study_instance_uid="1.2.3.source.study",
        frame_of_reference_uid="1.2.3.source.frame",
    )
    return ct


def test_written_ct_gets_a_new_series_not_the_source_series_of_its_handler(tmp_path):
    """Study and frame are taken from the handler; the series of the new images is not."""
    result = create_ct_series_dicom(_handler_from_a_source_series(), output_dir=tmp_path)

    slices = _written_slices(tmp_path)
    assert {str(s.SeriesInstanceUID) for s in slices} == {result["series_instance_uid"]}
    assert result["series_instance_uid"] != "1.2.3.source.series"
    assert {str(s.StudyInstanceUID) for s in slices} == {"1.2.3.source.study"}
    assert {str(s.FrameOfReferenceUID) for s in slices} == {"1.2.3.source.frame"}


def test_written_ct_uses_the_series_it_is_given(tmp_path):
    create_ct_series_dicom(
        _handler_from_a_source_series(), output_dir=tmp_path, series_instance_uid="1.2.3.new.series"
    )

    assert {str(s.SeriesInstanceUID) for s in _written_slices(tmp_path)} == {"1.2.3.new.series"}


def test_two_writes_of_one_handler_give_two_series(tmp_path):
    handler = _handler_from_a_source_series()

    first = create_ct_series_dicom(handler, output_dir=tmp_path / "a")
    second = create_ct_series_dicom(handler, output_dir=tmp_path / "b")

    assert first["series_instance_uid"] != second["series_instance_uid"]


def test_written_ct_states_the_study_date_it_is_given_and_dates_the_series_by_the_write(tmp_path):
    create_ct_series_dicom(
        _ct_handler(np.zeros((3, 3, 2))),
        output_dir=tmp_path,
        study_date="20190312",
        study_time="101500",
    )

    for written in _written_slices(tmp_path):
        assert written.StudyDate == "20190312"
        assert written.StudyTime == "101500"
        assert written.SeriesDate != "20190312"
        assert len(written.SeriesDate) == 8


def test_written_ct_states_an_empty_study_date_for_a_study_whose_date_is_unknown(tmp_path):
    """Type 2: present and empty - not the day of the conversion."""
    create_ct_series_dicom(
        _ct_handler(np.zeros((3, 3, 2))), output_dir=tmp_path, study_date="", study_time=""
    )

    for written in _written_slices(tmp_path):
        assert "StudyDate" in written and written.StudyDate == ""
        assert "StudyTime" in written and written.StudyTime == ""
        assert len(written.SeriesDate) == 8  # the series is still dated by the write


def test_written_ct_without_a_study_date_is_dated_by_the_write(tmp_path):
    """Direct call, new study: study date = series date = the day of writing."""
    create_ct_series_dicom(_ct_handler(np.zeros((3, 3, 2))), output_dir=tmp_path)

    for written in _written_slices(tmp_path):
        assert len(written.StudyDate) == 8
        assert written.StudyDate == written.SeriesDate
