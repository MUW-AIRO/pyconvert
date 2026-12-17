import json
from pathlib import Path

import numpy as np

from pyconvert.case import Case
from pyconvert.constants import Modality

MODALITIES = ["CT", "RTDOSE", "RTSTRUCT", "RTPLAN"]


def _build_nifti_roi_config(case_dir: Path) -> dict:
    roi_entries = []
    for mask_path in sorted(case_dir.glob("mask_*.nii.gz")):
        structure_name = mask_path.name.removeprefix("mask_").removesuffix(".nii.gz")
        roi_entries.append(
            {
                "canonical_name": structure_name,
                "file_names": [mask_path.name],
            }
        )

    return {
        "file_mapping": {
            "CT": "CT.nii.gz",
            "RTDOSE": "Dose_0.nii.gz",
            "RTPLAN": "plan.json",
        },
        "roi_definitions": roi_entries,
    }


def test_integration_dicom_case_roundtrips_through_nifti(
    dicom_filepath,
    preprocessing_config_path,
    roi_config_path,
    tmp_path,
):
    case_dir = dicom_filepath / "MrAlderson/Case1"
    original_case = Case.from_dicom(
        dicom_path=case_dir,
        modalities=MODALITIES,
        roi_config_path=roi_config_path,
    )

    original_case.preprocess_all(
        config_path=preprocessing_config_path,
        isocenter="plan",
    )

    nifti_output_dir = tmp_path / "MrAlderson_Case1_nifti"
    original_case.save_all_nifti(nifti_output_dir, save_uids=False)

    nifti_config_path = tmp_path / "nifti_roi_config.json"
    nifti_config_path.write_text(
        json.dumps(_build_nifti_roi_config(nifti_output_dir), indent=2),
        encoding="utf-8",
    )

    reloaded_case = Case.from_nifti(
        nifti_path=nifti_output_dir,
        roi_config_path=nifti_config_path,
        auto_reference=True,
    )

    assert reloaded_case.source_format == "nifti"
    assert set(reloaded_case.modalities) == {
        Modality.CT,
        Modality.RTDOSE,
        Modality.RTSTRUCT,
        Modality.RTPLAN,
    }

    original_ct = original_case.get_handler(Modality.CT)
    reloaded_ct = reloaded_case.get_handler(Modality.CT)
    assert reloaded_ct is not None
    # NIfTI loaders preserve native arrays; preprocessing materializes resampled data into GridData.
    assert reloaded_ct.image_array.shape == original_ct.grid_data.data.shape
    np.testing.assert_allclose(reloaded_ct.image_array, original_ct.grid_data.data, atol=1e-5)
    np.testing.assert_allclose(
        np.abs(reloaded_ct.input_voxel_size), original_ct.output_voxel_size, atol=1e-6
    )
    # UIDs round-trip: the NIfTI header carries the source DICOM identity.
    assert original_ct.uid_set is not None
    assert reloaded_ct.uid_set == original_ct.uid_set

    original_dose = original_case.get_handler(Modality.RTDOSE)
    reloaded_dose = reloaded_case.get_handler(Modality.RTDOSE)
    assert reloaded_dose is not None
    assert set(original_dose.grid_data_dict) == {0, 1}
    assert set(reloaded_dose.dose_distributions) == {0}
    np.testing.assert_allclose(
        reloaded_dose.dose_distributions[0],
        original_dose.grid_data_dict[0].data,
        atol=1e-5,
    )
    assert original_dose.uid_set is not None
    assert reloaded_dose.uid_set == original_dose.uid_set

    original_structures = original_case.get_handler(Modality.RTSTRUCT)
    reloaded_structures = reloaded_case.get_handler(Modality.RTSTRUCT)
    assert reloaded_structures is not None
    # structures is keyed by ROI number; compare by name across the DICOM->NIfTI reload.
    original_names = {s.name for s in original_structures.structures.values()}
    reloaded_names = {s.name for s in reloaded_structures.structures.values()}
    assert reloaded_names == original_names

    for structure_name in sorted(reloaded_names):
        original_mask = original_structures.get_struct(structure_name).grid_data.data
        reloaded_mask = reloaded_structures.get_struct(structure_name).mask
        assert reloaded_mask.shape == original_mask.shape
        np.testing.assert_array_equal(reloaded_mask, original_mask)

    assert original_structures.uid_set is not None
    assert reloaded_structures.uid_set == original_structures.uid_set

    original_plan = original_case.get_handler(Modality.RTPLAN)
    reloaded_plan = reloaded_case.get_handler(Modality.RTPLAN)
    assert reloaded_plan is not None
    assert reloaded_plan.plan_info["PatientID"] == original_plan.processed_plan_info["PatientID"]
    assert len(reloaded_plan.plan_info["BeamSequence"]) == len(
        original_plan.processed_plan_info["BeamSequence"]
    )
    assert original_plan.uid_set is not None
    assert reloaded_plan.uid_set == original_plan.uid_set
