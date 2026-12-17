"""Writing a case back to DICOM uses no deprecated pydicom API.

pydicom 3.0 deprecated ``save_as(write_like_original=...)`` in favour of
``enforce_file_format=...`` and will remove the old keyword in 4.0; every write warned. This
writes the preprocessed MrAlderson phantom in both identity modes (CT, RTSTRUCT, RTPLAN, plan and
beam RTDOSE, and the RTPLAN update by the dose writer) and fails on any DeprecationWarning that
pydicom raises, so a deprecated call cannot creep back in.
"""

import warnings

import pydicom
import pytest

from pyconvert.writers.reverse_case import write_case_dicom


@pytest.mark.parametrize("mode", ["reuse", "generate"])
def test_writing_a_case_raises_no_pydicom_deprecation_warning(
    reverse_preprocessed_case, tmp_path, mode
):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        write_case_dicom(reverse_preprocessed_case, tmp_path / mode, mode=mode)

    deprecations = [
        f"{w.filename}:{w.lineno}: {w.message}"
        for w in caught
        if issubclass(w.category, DeprecationWarning) and "pydicom" in w.filename
    ]
    assert deprecations == []
    # The files are still written in the DICOM File Format (preamble + "DICM" + file meta).
    written = sorted((tmp_path / mode).glob("*.dcm"))
    assert len(written) > 4
    for path in written:
        with open(path, "rb") as handle:
            assert handle.read(132)[128:] == b"DICM", path.name
        assert "TransferSyntaxUID" in pydicom.dcmread(path, stop_before_pixels=True).file_meta
