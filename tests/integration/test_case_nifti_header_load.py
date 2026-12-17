"""Loading a pipeline-written NIfTI/JSON case from its headers alone (no ROI config).

Tests:
- A phantom case written on its native grid reloads without a config: CT, plan + beam dose
  (merged into one handler, each with its own identity), every mask with its name, ROI number
  and ROI type, and the plan.
- A folder with a header-less NIfTI file refuses header loading and asks for a config.
- Dose files on different grids or with the same dose key are never merged silently.
"""

from __future__ import annotations

import shutil

import nibabel as nib
import numpy as np
import pytest

from pyconvert.case import Case
from pyconvert.constants import Modality
from pyconvert.handlers.dose import Dose
from tests.utils.native_grid import put_on_native_grids

MODALITIES = ["CT", "RTDOSE", "RTSTRUCT", "RTPLAN"]


@pytest.fixture
def native_nifti_case(dicom_filepath, roi_config_path, preprocessing_config_path, tmp_path):
    """The MrAlderson phantom written to NIfTI/JSON on its native grids (as released)."""
    case = Case.from_dicom(
        dicom_path=dicom_filepath / "MrAlderson/Case1",
        modalities=MODALITIES,
        roi_config_path=roi_config_path,
    )
    put_on_native_grids(case, config_path=preprocessing_config_path)
    out = tmp_path / "nifti"
    for handlers in case.modality_handlers.values():
        for handler in handlers.values():
            handler.save_nifti(out, save_uids=True)
    return case, out


def test_header_load_reconstructs_case_without_config(native_nifti_case):
    """Every modality comes back from the headers, with geometry and identity intact."""
    source, out = native_nifti_case
    case = Case.from_nifti(out)

    assert set(case.modalities) == {
        Modality.CT,
        Modality.RTDOSE,
        Modality.RTSTRUCT,
        Modality.RTPLAN,
    }

    src_ct, ct = source.get_handler(Modality.CT), case.get_handler(Modality.CT)
    np.testing.assert_allclose(ct.image_array, src_ct.grid_data.data, atol=1e-3)
    assert ct.uid_set.sop_instance_uid == src_ct.uid_set.sop_instance_uid
    # Positions come back in DICOM LPS (not the NIfTI RAS of the file), positive voxel sizes.
    np.testing.assert_allclose(ct.input_voxel_size, src_ct.input_voxel_size, atol=1e-5)
    np.testing.assert_allclose(ct.image_positions[0], src_ct.image_positions[0], atol=1e-4)
    # Tube voltage and patient position read from the source DICOM (phantom: 120 kV, HFS)
    # travel in the CT's header.
    assert src_ct.source_attributes == {"KVP": 120.0, "PatientPosition": "HFS"}
    assert ct.source_attributes == {"KVP": 120.0, "PatientPosition": "HFS"}

    src_dose = source.get_handler(Modality.RTDOSE)
    doses = case.get_handlers(Modality.RTDOSE)
    assert len(doses) == 1  # plan + beam files merged per plan
    dose = doses[0]
    assert set(dose.dose_distributions) == set(src_dose.dose_distributions)
    assert dose.dose_summation_types == src_dose.dose_summation_types
    np.testing.assert_allclose(dose.input_voxel_size, src_dose.input_voxel_size, atol=1e-5)
    np.testing.assert_allclose(dose.image_positions[0], src_dose.image_positions[0], atol=1e-4)
    for key, src_uid in src_dose.dose_uid_sets.items():
        assert dose.dose_uid_sets[key].sop_instance_uid == src_uid.sop_instance_uid
        np.testing.assert_allclose(
            dose.dose_distributions[key], src_dose.dose_distributions[key], rtol=1e-6, atol=1e-6
        )

    src_rs = source.get_handler(Modality.RTSTRUCT)
    rs = case.get_handler(Modality.RTSTRUCT)
    np.testing.assert_allclose(rs.image_positions[0], src_ct.image_positions[0], atol=1e-4)
    expected = {s.number: (s.name, s.roi_type) for s in src_rs.structures.values()}
    assert {s.number: (s.name, s.roi_type) for s in rs.structures.values()} == expected
    for number, structure in rs.structures.items():
        src_mask = np.asarray(src_rs.structures[number].grid_data.data) > 0
        assert np.array_equal(np.asarray(structure.mask) > 0, src_mask)

    assert case.get_handler(Modality.RTPLAN) is not None
    assert sorted(case.get_case_metadata()["structures"]) == sorted(n for n, _ in expected.values())


def test_header_load_rejects_headerless_nifti(native_nifti_case, tmp_path):
    """A NIfTI file without a pyconvert header means the case needs a config."""
    _source, out = native_nifti_case
    folder = tmp_path / "mixed"
    shutil.copytree(out, folder)
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), folder / "x.nii.gz")

    with pytest.raises(ValueError, match="roi_config_path"):
        Case.from_nifti(folder)


def test_merge_nifti_refuses_different_grids_and_duplicate_keys(native_nifti_case):
    """Dose merging never overwrites a dose or mixes grids."""
    _source, out = native_nifti_case
    plan_file = sorted(out.glob("Dose_0_*.nii.gz"))[0]

    with pytest.raises(ValueError, match="present in both"):
        Dose.merge_nifti([Dose.from_nifti(plan_file), Dose.from_nifti(plan_file)])

    shifted = Dose.from_nifti(sorted(out.glob("Dose_1_*.nii.gz"))[0])
    shifted.image_positions[0] = shifted.image_positions[0] + 1.0
    with pytest.raises(ValueError, match="different grids"):
        Dose.merge_nifti([Dose.from_nifti(plan_file), shifted])


def _identity(case: Case) -> dict:
    """Every UID and cross-reference of a header-loaded case, by object."""
    ct = case.get_handler(Modality.CT)
    dose = case.get_handlers(Modality.RTDOSE)[0]
    struct = case.get_handler(Modality.RTSTRUCT)
    plan = case.get_handler(Modality.RTPLAN)
    return {
        "ct": vars(ct.uid_set),
        "doses": {k: vars(u) for k, u in dose.dose_uid_sets.items()},
        "dose_refs": dose.referenced_uids,
        "struct": vars(struct.uid_set),
        "plan": vars(plan.uid_set),
        "plan_refs": plan.referenced_uids,
    }


def test_uid_free_file_names_load_with_identical_identity(native_nifti_case, tmp_path):
    """The released format (no UID in file names) reloads with every UID and reference intact."""
    source, with_uids = native_nifti_case
    plain = tmp_path / "plain"
    for handlers in source.modality_handlers.values():
        for handler in handlers.values():
            handler.save_nifti(plain, save_uids=False)

    names = sorted(p.name for p in plain.iterdir())
    assert "CT.nii.gz" in names and "plan.json" in names and "Dose_0.nii.gz" in names
    assert not any(
        any(ch.isdigit() for ch in n.split("_")[-1].split(".")[0])
        for n in names
        if n.startswith(("CT", "plan", "mask"))
    ), names  # no UID suffix
    assert len(names) == len(list(with_uids.iterdir()))  # nothing collapsed onto one name

    assert _identity(Case.from_nifti(plain)) == _identity(Case.from_nifti(with_uids))
