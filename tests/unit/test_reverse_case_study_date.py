"""Unit tests for the study date the reverse-path orchestrator gives a reused study.

``write_case_dicom(mode="reuse")`` writes into the source study, which already has a date.
The date is read from the CT anchor's source DICOM; without a source it is left empty, never
replaced by the day of the conversion.
"""

from types import SimpleNamespace

import pytest

from pyconvert.writers.reverse_case import _source_study_date_time


def test_source_study_date_and_time_are_read_from_the_first_source_slice():
    ct = SimpleNamespace(
        dicom_files=[
            SimpleNamespace(StudyDate="20190312", StudyTime="101500.000"),
            SimpleNamespace(StudyDate="20190313", StudyTime="111500.000"),
        ]
    )

    assert _source_study_date_time(ct) == ("20190312", "101500.000")


@pytest.mark.parametrize(
    "ct",
    [
        SimpleNamespace(),  # a handler that never had source DICOM (loaded from NIfTI)
        SimpleNamespace(dicom_files=None),
        SimpleNamespace(dicom_files=[]),
    ],
    ids=["no-attribute", "none", "empty"],
)
def test_case_without_source_dicom_has_no_study_date_to_reuse(ct):
    assert _source_study_date_time(ct) == ("", "")


def test_source_that_states_no_study_date_gives_empty_values():
    ct = SimpleNamespace(dicom_files=[SimpleNamespace(StudyDate="", StudyTime=None)])
    assert _source_study_date_time(ct) == ("", "")

    ct = SimpleNamespace(dicom_files=[SimpleNamespace()])
    assert _source_study_date_time(ct) == ("", "")
