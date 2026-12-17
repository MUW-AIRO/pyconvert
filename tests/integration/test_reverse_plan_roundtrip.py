"""Plan reverse round-trip test.

Writes the preprocessed MrAlderson plan back to DICOM through ``write_case_dicom``
(``gen_plan``), reloads the written RTPLAN via ``Plan.from_dicom``, re-preprocesses it
with the same config and ``interpolate=False``, and checks that the discrete plan and
per-beam fields round-trip losslessly via ``_assert_plan_matches_reference``
(PatientID/PlanLabel/PlanName, Fractions, Prescriptions, Arcs, MachineModel; per-beam
BeamType, NumberOfControlPoints, RadiationType, NominalBeamEnergy, PatientPosition,
GantryAngles length).

Reading the plan back also requires ``gen_dose`` to keep the plan's
``DoseReferenceSequence`` (with ``TargetPrescriptionDose``) when it updates the RTPLAN;
otherwise ``Plan.from_dicom -> check_prescription`` raises.
"""

import copy
from pathlib import Path

import pytest

from pyconvert.constants import Modality
from pyconvert.handlers.plan.plan_handler import Plan
from tests.utils.reference_fit import (
    _assert_plan_matches_reference,
    _assert_prescriptions_match,
)


def _readback_plan_info(case_dir: Path, config_path: Path) -> dict:
    """Reload the written RTPLAN and re-derive its processed plan info.

    Args:
        case_dir: Directory holding ``generated_rtplan.dcm``.
        config_path: Preprocessing config (must match the forward run so config-driven
            fields like MachineModel compare equal).

    Returns:
        dict: The read-back plan's ``processed_plan_info`` (interpolate=False default).
    """
    plan = Plan.from_dicom(case_dir)[0]
    plan.preprocess(config_path=config_path, interpolate=False)
    return plan.processed_plan_info


def test_plan_roundtrip_discrete_fields_lossless(
    reverse_preprocessed_case, reverse_written_case_dirs, preprocessing_config_path
):
    """The written plan round-trips lossless on every compared discrete field."""
    expected = reverse_preprocessed_case.get_handler(Modality.RTPLAN).processed_plan_info
    readback = _readback_plan_info(reverse_written_case_dirs["reuse"], preprocessing_config_path)
    _assert_plan_matches_reference(readback, expected)


def test_plan_roundtrip_respects_interpolate_false_default(
    reverse_preprocessed_case, reverse_written_case_dirs, preprocessing_config_path
):
    """The reverse re-preprocess uses interpolate=False: control-point counts are raw.

    The read-back ``NumberOfControlPoints`` and emitted ``GantryAngles`` match the
    forward plan's raw counts rather than the config's interpolated ``NUM_POINTS`` (180).
    """
    expected_beams = reverse_preprocessed_case.get_handler(Modality.RTPLAN).processed_plan_info[
        "BeamSequence"
    ]
    readback = _readback_plan_info(reverse_written_case_dirs["reuse"], preprocessing_config_path)

    for i, (exp_beam, rb_beam) in enumerate(
        zip(expected_beams, readback["BeamSequence"], strict=True)
    ):
        assert rb_beam.get("NumberOfControlPoints") == exp_beam.get("NumberOfControlPoints"), (
            f"beam {i} NumberOfControlPoints diverged on re-interpolation"
        )
        assert len(rb_beam.get("GantryAngles", [])) == len(exp_beam.get("GantryAngles", [])), (
            f"beam {i} GantryAngles length diverged on re-interpolation"
        )


def test_plan_roundtrip_detects_corruption(
    reverse_preprocessed_case, reverse_written_case_dirs, preprocessing_config_path
):
    """Corrupting a plan-level and a per-beam field breaks the check."""
    expected = reverse_preprocessed_case.get_handler(Modality.RTPLAN).processed_plan_info
    readback = _readback_plan_info(reverse_written_case_dirs["reuse"], preprocessing_config_path)

    # Baseline: unmutated read-back matches.
    _assert_plan_matches_reference(readback, expected)

    # A changed plan-level field must fail.
    mutated_plan = copy.deepcopy(readback)
    mutated_plan["PlanLabel"] = "not-the-real-label"
    with pytest.raises(AssertionError):
        _assert_plan_matches_reference(mutated_plan, expected)

    # A changed per-beam field must fail.
    mutated_beam = copy.deepcopy(readback)
    mutated_beam["BeamSequence"][0]["NumberOfControlPoints"] += 1
    with pytest.raises(AssertionError):
        _assert_plan_matches_reference(mutated_beam, expected)


def test_plan_roundtrip_asymx_lossless(
    reverse_preprocessed_case, reverse_written_case_dirs, preprocessing_config_path
):
    """ASYMX jaw positions survive the reverse write -> re-read round-trip.

    gen_plan writes ASYMX per control point from the stored data: the read-back per-CP
    ASYMX equals the forward plan's ASYMX (MrAlderson: a static [-200, 200] at all CPs).
    """
    expected = reverse_preprocessed_case.get_handler(Modality.RTPLAN).processed_plan_info
    readback = _readback_plan_info(reverse_written_case_dirs["reuse"], preprocessing_config_path)

    exp_beam = expected["BeamSequence"][0]
    rb_beam = readback["BeamSequence"][0]

    # The source beam has an ASYMX series to round-trip, one entry per control point.
    assert exp_beam.get("ASYMX") is not None, "source beam has no ASYMX to round-trip"
    assert len(exp_beam["ASYMX"]) == exp_beam["NumberOfControlPoints"]

    assert rb_beam.get("ASYMX") == exp_beam["ASYMX"], "ASYMX diverged on the reverse round-trip"

    # Corrupting the read-back ASYMX must break the equality.
    mutated = copy.deepcopy(rb_beam["ASYMX"])
    mutated[0] = [mutated[0][0] - 5.0, mutated[0][1] + 5.0]
    assert mutated != exp_beam["ASYMX"]


def test_plan_roundtrip_prescriptions_lossless(
    reverse_preprocessed_case, reverse_written_case_dirs, preprocessing_config_path
):
    """Every source TARGET prescription survives the write -> re-read round-trip.

    The reverse fixture is DICOM-origin (``dcm_plan`` is set), so ``gen_plan``'s
    ``deepcopy`` preserves the source ``DoseReferenceSequence`` and the read-back plan
    re-derives the same ``Prescriptions`` list.
    """
    expected = reverse_preprocessed_case.get_handler(Modality.RTPLAN).processed_plan_info
    readback = _readback_plan_info(reverse_written_case_dirs["reuse"], preprocessing_config_path)

    # The source has prescriptions to round-trip.
    assert expected.get("Prescriptions"), "source plan has no prescriptions to round-trip"

    _assert_prescriptions_match(readback, expected)

    # Corrupting a prescription dose must break the check.
    mutated = copy.deepcopy(readback)
    mutated["Prescriptions"][0]["dose"] = (mutated["Prescriptions"][0]["dose"] or 0.0) + 7.0
    with pytest.raises(AssertionError):
        _assert_prescriptions_match(mutated, expected)
