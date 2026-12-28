"""The default configs shipped in :mod:`pyconvert.configs`.

``load_config()`` without a path reads ``config_small.json`` from the package folder, and the
default DICOM ROI map maps common English spellings onto TG-263 names (exact lookup, case and
surrounding spaces ignored), as the README describes.
"""

from __future__ import annotations

import json

import pytest

from pyconvert.configs import CONFIG_DIR
from pyconvert.utils.load_config import load_config
from pyconvert.utils.roi_harmonizer import ROIHarmonizer


def test_default_config_is_config_small_from_the_package():
    assert load_config() == json.loads((CONFIG_DIR / "config_small.json").read_text())
    assert load_config()["OUTPUT_SIZE"] == [128, 128, 128]


def test_all_default_configs_are_shipped():
    names = {p.name for p in CONFIG_DIR.glob("*.json")}
    assert names == {
        "config_small.json",
        "config_large.json",
        "dcm_roi_config.json",
        "nifti_roi_config.json",
    }


@pytest.mark.parametrize(
    ("raw_name", "canonical"),
    [
        ("FemoralHead_L", "Femur_Head_L"),  # the phantom's name
        ("Femoral Head Right", "Femur_Head_R"),
        ("femur_head_l", "Femur_Head_L"),
        ("Urinary Bladder", "Bladder"),
        ("PTV_Prostate", "PTV"),
        ("CTVp", "CTV"),
        ("Bowel_Bag", "Bowel"),
        ("BODY", "Body"),
        ("External", "External"),
        ("Rectum", "Rectum"),
        ("Rectum_W", "Rectum_W"),
        ("Rectum_Water", "Rectum_W"),
        ("PTV_Pelvis", "PTV_Pelvis"),
        ("PTV_Nodes", "PTV_Pelvis"),
        ("Implant_L", "Implant_L"),
        ("Hip_Implant_L", "Implant_L"),
        ("Rektum", None),  # no language- or institution-specific names in the default map
        ("PTV_Prostata_gol_6000", None),
    ],
)
def test_default_roi_map_uses_tg263_names(raw_name, canonical):
    harmonizer = ROIHarmonizer(str(CONFIG_DIR / "dcm_roi_config.json"))
    assert harmonizer.harmonize_name(raw_name)["harmonized_name"] == canonical
