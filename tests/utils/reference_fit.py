import json
from pathlib import Path

import nibabel as nib
import numpy as np


def _first_matching_file(case_output_dir: Path, pattern: str) -> Path:
    matches = sorted(case_output_dir.glob(pattern))
    if not matches:
        raise AssertionError(f"No files matching '{pattern}' in {case_output_dir}")
    return matches[0]


# Discrete plan-level fields the forward path must reproduce exactly. These are
# plan metadata loaded straight from the RTPLAN, not resampled continuous data, so
# exact equality is appropriate. Fields absent on both sides compare equal (None).
# The "Prescriptions" list is compared separately by _assert_prescriptions_match.
_PLAN_LEVEL_DISCRETE_FIELDS = (
    "PatientID",
    "PlanLabel",
    "PlanName",
    "Fractions",
    "Arcs",
    "MachineModel",
)
# Discrete per-beam fields (identifiers/counts/config).
_BEAM_DISCRETE_FIELDS = (
    "BeamNumber",
    "BeamName",
    "PrimaryDosimeterUnit",
    "BeamType",
    "NumberOfControlPoints",
    "RadiationType",
    "NominalBeamEnergy",
    "FluenceMode",
    "FluenceModeID",
    "PatientPosition",
    "PatientSupportAngle",
    "LeafPositionBoundaries",
)


def _assert_prescriptions_match(plan_out: dict, plan_ref: dict) -> None:
    """Assert the ``Prescriptions`` list matches the reference element-wise.

    Entries are matched order-insensitively by their ``dose_reference_number``
    (the DICOM Type-1 identity), then every field
    (``referenced_roi_number``/``structure_type``/``dose``) is compared exactly,
    since prescriptions are discrete plan metadata and must be lossless.

    Args:
        plan_out: Plan JSON produced by a fresh pipeline run (or a round-trip).
        plan_ref: The committed reference (or expected) plan JSON.

    Raises:
        AssertionError: If the lists differ in length, in their set of
            ``dose_reference_number`` keys, or on any per-entry field.
    """
    presc_out = plan_out.get("Prescriptions")
    presc_ref = plan_ref.get("Prescriptions")
    assert presc_out is not None, "Plan output is missing the 'Prescriptions' list"
    assert presc_ref is not None, "Reference plan is missing the 'Prescriptions' list"
    assert len(presc_out) == len(presc_ref), (
        f"Prescription count differs: {len(presc_out)} != {len(presc_ref)}"
    )

    by_num_out = {p["dose_reference_number"]: p for p in presc_out}
    by_num_ref = {p["dose_reference_number"]: p for p in presc_ref}
    assert by_num_out.keys() == by_num_ref.keys(), (
        f"Prescription dose_reference_numbers differ: {sorted(by_num_out)} != {sorted(by_num_ref)}"
    )

    for num in by_num_ref:
        entry_out = by_num_out[num]
        entry_ref = by_num_ref[num]
        for field in ("referenced_roi_number", "structure_type", "dose"):
            assert entry_out.get(field) == entry_ref.get(field), (
                f"Prescription {num} field '{field}' differs: "
                f"{entry_out.get(field)!r} != {entry_ref.get(field)!r}"
            )


def _assert_plan_matches_reference(plan_out: dict, plan_ref: dict) -> None:
    """Assert the forward-path plan JSON matches the reference on discrete fields.

    Compares the key discrete plan and per-beam fields (identifiers, fraction/arc
    counts, machine and beam configuration, control-point count, gantry-angle
    count) and the ``Prescriptions`` list. Resampled volume data is checked by the
    caller's array comparison.

    Args:
        plan_out: Plan JSON produced by a fresh pipeline run.
        plan_ref: The committed reference plan JSON.

    Raises:
        AssertionError: If any compared discrete field diverges, the beam count
            differs, or the prescriptions diverge.
    """
    for key in _PLAN_LEVEL_DISCRETE_FIELDS:
        assert plan_out.get(key) == plan_ref.get(key), (
            f"Plan field '{key}' differs: {plan_out.get(key)!r} != {plan_ref.get(key)!r}"
        )

    _assert_prescriptions_match(plan_out, plan_ref)

    beams_out = plan_out["BeamSequence"]
    beams_ref = plan_ref["BeamSequence"]
    assert len(beams_out) == len(beams_ref), (
        f"Beam count differs: {len(beams_out)} != {len(beams_ref)}"
    )

    for i, (beam_out, beam_ref) in enumerate(zip(beams_out, beams_ref, strict=True)):
        for key in _BEAM_DISCRETE_FIELDS:
            assert beam_out.get(key) == beam_ref.get(key), (
                f"Beam {i} field '{key}' differs: {beam_out.get(key)!r} != {beam_ref.get(key)!r}"
            )
        len_out = len(beam_out.get("GantryAngles", []))
        len_ref = len(beam_ref.get("GantryAngles", []))
        assert len_out == len_ref, f"Beam {i} GantryAngles length differs: {len_out} != {len_ref}"


def assert_pipeline_outputs(case_output_dir: Path, extension: str) -> None:
    assert sorted(case_output_dir.glob(f"CT_*.{extension}")), (
        f"Missing CT output in {case_output_dir}"
    )
    assert sorted(case_output_dir.glob(f"Dose_*_*.{extension}")), (
        f"Missing dose output in {case_output_dir}"
    )
    assert sorted(case_output_dir.glob("plan_*.json")), (
        f"Missing plan JSON output in {case_output_dir}"
    )
    assert sorted(case_output_dir.glob(f"mask_*_*.{extension}")), (
        f"Missing structure mask outputs in {case_output_dir}"
    )


def assert_numpy_case_fits_reference(case_output_dir: Path, reference_case_dir: Path) -> None:
    ct_out = np.load(_first_matching_file(case_output_dir, "CT_*.npy")).astype(np.float32)
    ct_ref = nib.load(reference_case_dir / "CT.nii.gz").get_fdata().astype(np.float32)

    assert ct_out.shape == ct_ref.shape
    assert np.isfinite(ct_out).all()
    assert abs(float(np.mean(ct_out)) - float(np.mean(ct_ref))) < 150.0
    assert abs(float(np.std(ct_out)) - float(np.std(ct_ref))) < 150.0
    assert abs(float(np.mean(ct_out > -1000)) - float(np.mean(ct_ref > -1000))) < 0.12

    for dose_ref_path in sorted(reference_case_dir.glob("Dose_*.nii.gz")):
        dose_key = dose_ref_path.stem.split(".")[0].split("_")[1]
        dose_out = np.load(_first_matching_file(case_output_dir, f"Dose_{dose_key}_*.npy")).astype(
            np.float32
        )
        dose_ref = nib.load(dose_ref_path).get_fdata().astype(np.float32)

        assert dose_out.shape == dose_ref.shape
        assert np.isfinite(dose_out).all()
        assert abs(float(np.mean(dose_out)) - float(np.mean(dose_ref))) < 0.2
        assert abs(float(np.percentile(dose_out, 99)) - float(np.percentile(dose_ref, 99))) < 0.5

    for mask_ref_path in sorted(reference_case_dir.glob("mask_*.nii.gz")):
        structure_name = mask_ref_path.stem.split(".")[0].replace("mask_", "")
        mask_out = np.load(
            _first_matching_file(case_output_dir, f"mask_{structure_name}_*.npy")
        ).astype(np.uint8)
        mask_ref = nib.load(mask_ref_path).get_fdata().astype(np.uint8)

        assert mask_out.shape == mask_ref.shape

        intersection = np.sum((mask_out > 0) & (mask_ref > 0))
        denominator = np.sum(mask_out > 0) + np.sum(mask_ref > 0)
        dice = 1.0 if denominator == 0 else (2.0 * intersection) / denominator

        ref_volume = np.sum(mask_ref > 0)
        out_volume = np.sum(mask_out > 0)
        if ref_volume > 0:
            volume_ratio = out_volume / ref_volume
            assert 0.75 < volume_ratio < 1.25, (
                f"Mask volume ratio out of range for {structure_name}: {volume_ratio:.3f}"
            )

        assert dice > 0.85, f"Mask fit too low for {structure_name}: dice={dice:.4f}"

    with open(_first_matching_file(case_output_dir, "plan_*.json"), encoding="utf-8") as f:
        plan_out = json.load(f)
    with open(reference_case_dir / "plan.json", encoding="utf-8") as f:
        plan_ref = json.load(f)

    _assert_plan_matches_reference(plan_out, plan_ref)


def assert_nifti_case_near_perfect_reference(
    case_output_dir: Path, reference_case_dir: Path
) -> None:
    ct_out = (
        nib.load(_first_matching_file(case_output_dir, "CT_*.nii.gz"))
        .get_fdata()
        .astype(np.float32)
    )
    ct_ref = nib.load(reference_case_dir / "CT.nii.gz").get_fdata().astype(np.float32)
    assert ct_out.shape == ct_ref.shape
    assert np.isfinite(ct_out).all()
    assert abs(float(np.mean(ct_out)) - float(np.mean(ct_ref))) < 5.0
    assert abs(float(np.std(ct_out)) - float(np.std(ct_ref))) < 5.0
    assert abs(float(np.percentile(ct_out, 99)) - float(np.percentile(ct_ref, 99))) < 2.0
    assert abs(float(np.mean(ct_out > -1000)) - float(np.mean(ct_ref > -1000))) < 0.02

    for dose_ref_path in sorted(reference_case_dir.glob("Dose_*.nii.gz")):
        dose_key = dose_ref_path.stem.split(".")[0].split("_")[1]
        dose_out = (
            nib.load(_first_matching_file(case_output_dir, f"Dose_{dose_key}_*.nii.gz"))
            .get_fdata()
            .astype(np.float32)
        )
        dose_ref = nib.load(dose_ref_path).get_fdata().astype(np.float32)
        assert dose_out.shape == dose_ref.shape
        assert np.isfinite(dose_out).all()
        assert abs(float(np.mean(dose_out)) - float(np.mean(dose_ref))) < 1e-3
        assert abs(float(np.percentile(dose_out, 99)) - float(np.percentile(dose_ref, 99))) < 1e-2

    for mask_ref_path in sorted(reference_case_dir.glob("mask_*.nii.gz")):
        structure_name = mask_ref_path.stem.split(".")[0].replace("mask_", "")
        mask_out = (
            nib.load(_first_matching_file(case_output_dir, f"mask_{structure_name}_*.nii.gz"))
            .get_fdata()
            .astype(np.uint8)
        )
        mask_ref = nib.load(mask_ref_path).get_fdata().astype(np.uint8)
        assert mask_out.shape == mask_ref.shape

        intersection = np.sum((mask_out > 0) & (mask_ref > 0))
        denominator = np.sum(mask_out > 0) + np.sum(mask_ref > 0)
        dice = 1.0 if denominator == 0 else (2.0 * intersection) / denominator

        ref_volume = np.sum(mask_ref > 0)
        out_volume = np.sum(mask_out > 0)
        if ref_volume > 0:
            volume_ratio = out_volume / ref_volume
            assert 0.9 < volume_ratio < 1.1, (
                f"NIfTI mask volume ratio out of range for {structure_name}: {volume_ratio:.3f}"
            )

        assert dice > 0.88, f"NIfTI mask fit too low for {structure_name}: dice={dice:.4f}"

    with open(_first_matching_file(case_output_dir, "plan_*.json"), encoding="utf-8") as f:
        plan_out = json.load(f)
    with open(reference_case_dir / "plan.json", encoding="utf-8") as f:
        plan_ref = json.load(f)

    _assert_plan_matches_reference(plan_out, plan_ref)


def assert_nifti_case_exact_reference(case_output_dir: Path, reference_case_dir: Path) -> None:
    """Compare NIfTI outputs against the committed NIfTI reference, element-wise.

    Unlike the aggregate-statistics comparisons (``assert_numpy_case_fits_reference``,
    which a spatial shift can pass because mean/std are preserved), this checks
    every voxel against the committed reference.

    Tolerances:
        * Masks are discrete labels and are compared exactly
          (``assert_array_equal``).
        * CT and dose are stored as ``float32`` in the reference NIfTI, so a
          fresh run and the committed reference are bit-identical on the same
          architecture (measured max ``|diff| == 0``). CT/dose are compared with
          an element-wise tolerance (``rtol=1e-3, atol=1e-2``) so a cross-platform
          CI run cannot flake on interpolation rounding while any real spatial or
          intensity regression (tens to hundreds of HU across many voxels) is
          still caught.

    Args:
        case_output_dir: Directory holding a fresh pipeline run's NIfTI outputs.
        reference_case_dir: The committed golden NIfTI reference directory.

    Raises:
        AssertionError: If any output voxel diverges beyond the stated tolerance.
    """
    ct_out = (
        nib.load(_first_matching_file(case_output_dir, "CT_*.nii.gz"))
        .get_fdata()
        .astype(np.float32)
    )
    ct_ref = nib.load(reference_case_dir / "CT.nii.gz").get_fdata().astype(np.float32)
    assert ct_out.shape == ct_ref.shape
    assert np.isfinite(ct_out).all()
    np.testing.assert_allclose(ct_out, ct_ref, rtol=1e-3, atol=1e-2)

    for dose_ref_path in sorted(reference_case_dir.glob("Dose_*.nii.gz")):
        dose_key = dose_ref_path.stem.split(".")[0].split("_")[1]
        dose_out = (
            nib.load(_first_matching_file(case_output_dir, f"Dose_{dose_key}_*.nii.gz"))
            .get_fdata()
            .astype(np.float32)
        )
        dose_ref = nib.load(dose_ref_path).get_fdata().astype(np.float32)
        assert dose_out.shape == dose_ref.shape
        assert np.isfinite(dose_out).all()
        np.testing.assert_allclose(dose_out, dose_ref, rtol=1e-3, atol=1e-2)

    for mask_ref_path in sorted(reference_case_dir.glob("mask_*.nii.gz")):
        structure_name = mask_ref_path.stem.split(".")[0].replace("mask_", "")
        mask_out = (
            nib.load(_first_matching_file(case_output_dir, f"mask_{structure_name}_*.nii.gz"))
            .get_fdata()
            .astype(np.uint8)
        )
        mask_ref = nib.load(mask_ref_path).get_fdata().astype(np.uint8)
        assert mask_out.shape == mask_ref.shape
        np.testing.assert_array_equal(
            mask_out, mask_ref, err_msg=f"Mask voxels differ for {structure_name}"
        )

    with open(_first_matching_file(case_output_dir, "plan_*.json"), encoding="utf-8") as f:
        plan_out = json.load(f)
    with open(reference_case_dir / "plan.json", encoding="utf-8") as f:
        plan_ref = json.load(f)

    _assert_plan_matches_reference(plan_out, plan_ref)
