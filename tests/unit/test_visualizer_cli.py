"""Tests for the viewer launcher ``python -m pyconvert.visualizer`` (no window is opened).

Tests:
- --dicom loads the phantom with every ROI by default and hands the case to the viewer.
- --nifti loads a pipeline-written NIfTI/JSON case from its headers.
- Exactly one source is required.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import pyconvert.visualizer.__main__ as cli
from pyconvert.constants import Modality
from tests.utils.native_grid import put_on_native_grids

PHANTOM = Path(__file__).resolve().parents[1] / "example_data" / "dicom" / "MrAlderson" / "Case1"


@pytest.fixture
def launched(monkeypatch):
    """Capture the case handed to the viewer instead of opening a window."""
    seen: list = []
    monkeypatch.setattr(cli, "_launch", lambda case: seen.append(case) or 0)
    return seen


def test_dicom_shows_every_roi_by_default(launched):
    """Without --roi-config all RTSTRUCT ROIs are loaded under their original names."""
    assert cli.main(["--dicom", str(PHANTOM)]) == 0
    (case,) = launched
    assert {Modality.CT, Modality.RTDOSE, Modality.RTSTRUCT, Modality.RTPLAN} <= set(
        case.modalities
    )
    all_rois = case.get_handler(Modality.RTSTRUCT).structures

    configured = (
        cli.load_case(
            PHANTOM,
            None,
            Path(__file__).resolve().parents[2] / "src/pyconvert/configs/dcm_roi_config.json",
        )
        .get_handler(Modality.RTSTRUCT)
        .structures
    )
    assert len(all_rois) >= len(configured)


def test_nifti_case_loads_from_headers(launched, tmp_path):
    """A pipeline-written NIfTI/JSON folder opens without any config."""
    source = cli.load_case(PHANTOM, None, None)
    put_on_native_grids(source)
    for handlers in source.modality_handlers.values():
        for handler in handlers.values():
            handler.save_nifti(tmp_path, save_uids=True)

    assert cli.main(["--nifti", str(tmp_path)]) == 0
    (case,) = launched
    assert case.source_format == "nifti"
    assert {Modality.CT, Modality.RTDOSE, Modality.RTSTRUCT} <= set(case.modalities)


def test_exactly_one_source_is_required():
    """Neither or both sources is rejected."""
    with pytest.raises(SystemExit):
        cli.main([])
    with pytest.raises(SystemExit):
        cli.main(["--dicom", "a", "--nifti", "b"])
    with pytest.raises(ValueError):
        cli.load_case(None, None, None)
