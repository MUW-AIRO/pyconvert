"""Loading an RTSTRUCT through an ROI map: exact names only, conflicts raise, omissions are logged.

Runs on the committed MrAlderson phantom, whose RTSTRUCT holds the ROIs Body, PTV, Bladder,
Rectum, FemoralHead_L and FemoralHead_R. The lookup itself is unit-tested in
``tests/unit/test_roi_harmonizer.py``; this file checks what the structure-set loader does with
its result.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from pyconvert.handlers.structure_set import StructureSet
from pyconvert.utils.roi_harmonizer import ROIConflictError


def _roi_map(tmp_path: Path, definitions: list[dict]) -> Path:
    path = tmp_path / "roi_map.json"
    path.write_text(json.dumps({"roi_definitions": definitions}), encoding="utf-8")
    return path


def _loaded_roi_names(dicom_filepath: Path, roi_map: Path) -> dict[str, str]:
    handlers = StructureSet.from_dicom(dicom_filepath / "MrAlderson/Case1", roi_config_path=roi_map)
    assert len(handlers) == 1
    return dict(handlers[0].roi_name_map)


def test_only_rois_in_the_map_are_loaded_and_the_rest_is_reported(dicom_filepath, tmp_path, caplog):
    roi_map = _roi_map(
        tmp_path,
        [
            {"canonical_name": "Target", "synonyms": ["PTV"]},
            {"canonical_name": "Bladder", "synonyms": []},
            {"canonical_name": "Rektum", "synonyms": ["Rectum_new", "Rectu"]},  # near misses only
        ],
    )

    with caplog.at_level(logging.INFO, logger="pyconvert.handlers.structure_set"):
        names = _loaded_roi_names(dicom_filepath, roi_map)

    # "Rectum" is close to every name listed for Rektum, and is still not taken.
    assert names == {"PTV": "Target", "Bladder": "Bladder"}
    report = next(r.getMessage() for r in caplog.records if "not in the ROI map" in r.getMessage())
    assert report.startswith("4 of 6 ROIs")
    for left_out in ("Body", "Rectum", "FemoralHead_L", "FemoralHead_R"):
        assert left_out in report


def test_two_rois_for_one_canonical_name_stop_the_load(dicom_filepath, tmp_path):
    roi_map = _roi_map(
        tmp_path,
        [{"canonical_name": "FemoralHead", "synonyms": ["FemoralHead_L", "FemoralHead_R"]}],
    )

    with pytest.raises(ROIConflictError, match="FemoralHead_L.*FemoralHead_R.*both map to"):
        _loaded_roi_names(dicom_filepath, roi_map)
