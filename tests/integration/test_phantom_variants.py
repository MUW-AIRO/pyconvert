"""Integration tests for the MrAlderson phantom suite and anatomical variants.

Verifies the 7 committed DICOM cases under ``tests/example_data/dicom/``:

* ``MrAlderson/Case1`` — baseline 1-arc CW VMAT
* ``MrAlderson/Case2`` — 2-arc CW/CCW VMAT with distinct per-beam doses
* ``MrAlderson_Bariatric/Case1`` — expanded body habitus with intact CT couch
* ``MrAlderson_FullBladder/Case1`` — distended bladder, contracted rectum, shifted PTV
* ``MrAlderson_HipImplant/Case1`` — 3-beam static IMRT + Titanium override on ``zMetal_Implant``
* ``MrAlderson_PelvicNodes/Case1`` — 3-arc CW/CCW/CW VMAT SIB (``PTV`` + ``PTVn``)
* ``MrAlderson_RectalGas/Case1`` — dilated gas-filled rectum + water-overridden ``zRectum_W`` copy
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
import pytest

from pyconvert.case import Case
from pyconvert.constants import Modality
from pyconvert.preprocess import Preprocessor
from pyconvert.writers.reverse_case import write_case_dicom

REPO_ROOT = Path(__file__).resolve().parents[2]
DICOM_ROOT = REPO_ROOT / "tests" / "example_data" / "dicom"
ROI_CONFIG = REPO_ROOT / "src" / "pyconvert" / "configs" / "dcm_roi_config.json"
CONFIG_SMALL = REPO_ROOT / "src" / "pyconvert" / "configs" / "config_small.json"

EXPECTED_CASES = [
    "MrAlderson/Case1",
    "MrAlderson/Case2",
    "MrAlderson_Bariatric/Case1",
    "MrAlderson_FullBladder/Case1",
    "MrAlderson_HipImplant/Case1",
    "MrAlderson_PelvicNodes/Case1",
    "MrAlderson_RectalGas/Case1",
]


def test_preprocessor_discovers_all_seven_phantom_cases():
    """All 7 MrAlderson cases follow the <Patient>/<Case>/ layout expected by Preprocessor."""
    preproc = Preprocessor(input_folder=DICOM_ROOT, source_format="dicom")
    found = [p.relative_to(DICOM_ROOT).as_posix() for p in preproc.get_case_folders()]
    assert found == EXPECTED_CASES


@pytest.mark.parametrize("rel_case", EXPECTED_CASES)
def test_phantom_case_uid_consistency_and_zero_dropped_rois(rel_case: str):
    """Every committed phantom case has consistent UIDs and keeps all ROIs under dcm_roi_config."""
    case_dir = DICOM_ROOT / rel_case
    case_raw = Case.from_dicom(case_dir, modalities=["RTSTRUCT"], roi_config_path=None)
    case_cfg = Case.from_dicom(
        case_dir,
        modalities=["CT", "RTSTRUCT", "RTPLAN", "RTDOSE"],
        roi_config_path=ROI_CONFIG,
    )

    assert case_cfg.uid_graph.validate() == []
    raw_names = {s.name for s in case_raw.get_handler(Modality.RTSTRUCT).structures.values()}
    cfg_names = {s.name for s in case_cfg.get_handler(Modality.RTSTRUCT).structures.values()}
    # All committed DICOM RTSTRUCTs already conform to TG-263 / ProstArc Table S5 names.
    assert raw_names == cfg_names
    assert {"Body", "PTV", "Bladder", "Rectum", "Femur_Head_L", "Femur_Head_R"}.issubset(raw_names)

    # Anonymisation gate: no institution or physician metadata on representative files.
    for mod_prefix in ("CT", "RS", "RP", "RD"):
        matches = sorted(case_dir.glob(f"{mod_prefix}*.dcm"))
        if matches:
            ds = pydicom.dcmread(matches[0], stop_before_pixels=True)
            for tag in ("InstitutionName", "ReferringPhysicianName", "OperatorsName"):
                val = getattr(ds, tag, None)
                assert not (val and str(val).strip()), (
                    f"{rel_case}/{matches[0].name} has {tag}={val!r}"
                )


def test_case2_two_arc_vmat_with_distinct_beam_doses():
    """MrAlderson/Case2 showcases a 2-arc CW/CCW VMAT plan with distinct per-beam doses."""
    case = Case.from_dicom(
        DICOM_ROOT / "MrAlderson" / "Case2",
        modalities=["CT", "RTSTRUCT", "RTPLAN", "RTDOSE"],
        roi_config_path=ROI_CONFIG,
    )
    case.preprocess_all(config_path=CONFIG_SMALL, isocenter="plan")

    beams = case.get_handler(Modality.RTPLAN).processed_plan_info["BeamSequence"]
    assert len(beams) == 2
    assert [b["BeamType"] for b in beams] == ["DYNAMIC", "DYNAMIC"]
    assert [b["GantryRotationDirection"] for b in beams] == ["CW", "CC"]

    dose_h = case.get_handler(Modality.RTDOSE)
    assert sorted(dose_h.grid_data_dict.keys()) == [0, 1, 2]
    assert not np.allclose(dose_h.grid_data_dict[1].data, dose_h.grid_data_dict[2].data)


def test_pelvic_nodes_three_arc_sib_plan():
    """MrAlderson_PelvicNodes/Case1 showcases a 3-arc VMAT SIB plan (PTV + PTVn)."""
    case = Case.from_dicom(
        DICOM_ROOT / "MrAlderson_PelvicNodes" / "Case1",
        modalities=["CT", "RTSTRUCT", "RTPLAN", "RTDOSE"],
        roi_config_path=ROI_CONFIG,
    )
    case.preprocess_all(config_path=CONFIG_SMALL, isocenter="plan")

    ss = case.get_handler(Modality.RTSTRUCT)
    roi_names = {s.name for s in ss.structures.values()}
    assert {"PTV", "PTVn"}.issubset(roi_names)

    plan_info = case.get_handler(Modality.RTPLAN).processed_plan_info
    beams = plan_info["BeamSequence"]
    assert len(beams) == 3
    assert [b["GantryRotationDirection"] for b in beams] == ["CW", "CC", "CW"]

    dose_h = case.get_handler(Modality.RTDOSE)
    assert sorted(dose_h.grid_data_dict.keys()) == [0, 1, 2, 3]


def test_hip_implant_static_imrt_and_titanium_material_roundtrip(tmp_path):
    """MrAlderson_HipImplant/Case1 showcases static IMRT and Titanium override round-trip."""
    case = Case.from_dicom(
        DICOM_ROOT / "MrAlderson_HipImplant" / "Case1",
        modalities=["CT", "RTSTRUCT", "RTPLAN", "RTDOSE"],
        roi_config_path=ROI_CONFIG,
    )
    case.preprocess_all(config_path=CONFIG_SMALL, isocenter="plan")

    beams = case.get_handler(Modality.RTPLAN).processed_plan_info["BeamSequence"]
    assert len(beams) == 3
    assert all(b["BeamType"] == "STATIC" and b["PlanType"] == "IMRT" for b in beams)
    assert sorted(case.get_handler(Modality.RTDOSE).grid_data_dict.keys()) == [0, 1, 2, 3]

    # NIfTI header-only round-trip preserves Titanium material & density (4.54)
    nifti_dir = tmp_path / "hip_nifti"
    case.save_all_nifti(nifti_dir)
    case_nifti = Case.from_nifti(nifti_dir)
    nifti_structs = case_nifti.get_handler(Modality.RTSTRUCT).structures.values()
    imp_nifti = [s for s in nifti_structs if s.name == "zMetal_Implant"][0]
    assert imp_nifti.material == "Titanium"
    assert imp_nifti.physical_properties is not None
    assert float(imp_nifti.physical_properties["REL_MASS_DENSITY"]) == pytest.approx(4.54)

    # Reverse DICOM round-trip preserves Titanium material & density
    dcm_dir = tmp_path / "hip_dcm"
    write_case_dicom(case, dcm_dir, mode="reuse")
    case_rt = Case.from_dicom(
        dcm_dir,
        modalities=["CT", "RTSTRUCT", "RTPLAN", "RTDOSE"],
        roi_config_path=ROI_CONFIG,
    )
    assert case_rt.uid_graph.validate() == []
    rt_structs = case_rt.get_handler(Modality.RTSTRUCT).structures.values()
    imp_rt = [s for s in rt_structs if s.name == "zMetal_Implant"][0]
    assert imp_rt.material == "Titanium"
    assert float(imp_rt.physical_properties["REL_MASS_DENSITY"]) == pytest.approx(4.54)


def test_rectal_gas_water_override_pair_roundtrip(tmp_path):
    """MrAlderson_RectalGas/Case1 has identical Rectum and water-overridden zRectum_W ROIs."""
    case = Case.from_dicom(
        DICOM_ROOT / "MrAlderson_RectalGas" / "Case1",
        modalities=["CT", "RTSTRUCT", "RTPLAN", "RTDOSE"],
        roi_config_path=ROI_CONFIG,
    )
    case.preprocess_all(config_path=CONFIG_SMALL, isocenter="plan")

    ss = case.get_handler(Modality.RTSTRUCT)
    by_name = {s.name: s for s in ss.structures.values()}
    assert "Rectum" in by_name and "zRectum_W" in by_name
    assert np.array_equal(by_name["Rectum"].grid_data.data, by_name["zRectum_W"].grid_data.data)
    assert by_name["Rectum"].material is None
    assert by_name["zRectum_W"].material == "Water"
    assert float(by_name["zRectum_W"].physical_properties["REL_MASS_DENSITY"]) == pytest.approx(1.0)

    # NIfTI header-only round-trip preserves the Water override
    nifti_dir = tmp_path / "gas_nifti"
    case.save_all_nifti(nifti_dir)
    case_nifti = Case.from_nifti(nifti_dir)
    nifti_structs = case_nifti.get_handler(Modality.RTSTRUCT).structures.values()
    rect_w_nifti = [s for s in nifti_structs if s.name == "zRectum_W"][0]
    assert rect_w_nifti.material == "Water"
    assert float(rect_w_nifti.physical_properties["REL_MASS_DENSITY"]) == pytest.approx(1.0)
