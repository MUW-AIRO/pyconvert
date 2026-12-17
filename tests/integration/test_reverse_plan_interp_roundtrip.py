"""Gantry angles of an interpolated VMAT plan survive the reverse path.

Preprocesses the MrAlderson plan with ``interpolate=True``, writes it back through
``gen_plan`` (``create_dicom_plan``), reloads the written RTPLAN via ``Plan.from_dicom``,
and checks the per-control-point gantry angles equal the interpolated angles in the
native (IEC / DICOM) frame, near-exact after the DICOM ``DS`` round-trip. The MrAlderson
VMAT arc is back-entering (210 deg CW through gantry 0 to 150 deg), so it crosses the
0/360 wrap. A +180-shifted expectation must fail.
"""

from pathlib import Path

import numpy as np
import pytest

from pyconvert.handlers.data_reader import DataReader
from pyconvert.handlers.plan.plan_handler import Plan
from pyconvert.writers.gen_plan import create_dicom_plan


def _preprocess_interpolated_and_write(dicom_dir: Path, config_path: Path, out_dir: Path) -> Plan:
    """Preprocess the plan with ``interpolate=True`` and write it back via ``gen_plan``.

    Args:
        dicom_dir: Directory holding the source DICOM case (CT/RTSTRUCT/RTPLAN).
        config_path: Preprocessing config (``NUM_POINTS`` drives the interpolated count).
        out_dir: Directory to write ``generated_rtplan.dcm`` into.

    Returns:
        Plan: The forward (interpolated) plan handler; its ``processed_plan_info``
        carries the expected native interpolated gantry angles.
    """
    plan = Plan.from_dicom(dicom_dir)[0]
    plan.preprocess(config_path=config_path, interpolate=True)
    struct = DataReader(dicom_dir, DICOM_module="RT Structure Set Storage").dcm_files[0]
    create_dicom_plan(plan=plan, output_dir=out_dir, structure_set=struct)
    return plan


def _readback_gantry_angles(out_dir: Path) -> list[list[float]]:
    """Reload the written RTPLAN and read each beam's per-CP gantry angles (native).

    Args:
        out_dir: Directory holding ``generated_rtplan.dcm``.

    Returns:
        list[list[float]]: Per-beam lists of read-back native gantry angles.
    """
    reloaded = Plan.from_dicom(out_dir)[0]
    return [[cp.gantry_angle for cp in beam.control_points] for beam in reloaded.beam_sequence]


def test_reverse_interpolated_plan_gantry_angles_roundtrip_native(
    dicom_filepath, preprocessing_config_path, tmp_path
):
    """An ``interpolate=True`` plan round-trips gantry angles with no 180 offset.

    Every read-back per-CP angle equals the forward interpolated native angle.
    Interpolation produces ``NUM_POINTS`` = 180 CPs from the 76 raw ones.
    """
    plan = _preprocess_interpolated_and_write(
        dicom_filepath / "MrAlderson/Case1", preprocessing_config_path, tmp_path
    )
    expected_beams = plan.processed_plan_info["BeamSequence"]
    readback = _readback_gantry_angles(tmp_path)

    # Interpolation ran on the VMAT beam(s).
    assert expected_beams, "no beams to round-trip"
    assert all(beam["IsInterpolated"] for beam in expected_beams)
    assert len(readback) == len(expected_beams)

    for exp_beam, rb_angles in zip(expected_beams, readback, strict=True):
        exp = np.array(exp_beam["GantryAngles"], dtype=float)
        rb = np.array(rb_angles, dtype=float)
        # Interpolation densified the arc to 180 CPs (76 raw).
        assert exp.shape == (180,)
        assert rb.shape == exp.shape
        # Native round-trip, near-exact (values survive the DICOM DS round-trip).
        np.testing.assert_allclose(rb, exp, atol=1e-2)


def test_reverse_interpolated_plan_rejects_180_shift(
    dicom_filepath, preprocessing_config_path, tmp_path
):
    """A +180-shifted expectation does not match the read-back angles.

    Confirms the arc crosses the 0/360 wrap and that the read-back angles are in the
    native frame rather than a +180-shifted one.
    """
    plan = _preprocess_interpolated_and_write(
        dicom_filepath / "MrAlderson/Case1", preprocessing_config_path, tmp_path
    )
    exp = np.array(plan.processed_plan_info["BeamSequence"][0]["GantryAngles"], dtype=float)
    rb = np.array(_readback_gantry_angles(tmp_path)[0], dtype=float)

    # Native round-trip holds...
    np.testing.assert_allclose(rb, exp, atol=1e-2)
    # ...on a 0/360-crossing arc (back-entering: 210 CW through 0 to 150).
    assert exp.min() < 5.0 and exp.max() > 355.0
    # A +180-shifted expectation, as a writer storing a shifted frame would produce,
    # must not match.
    shifted = np.mod(exp + 180.0, 360.0)
    assert not np.allclose(rb, shifted, atol=1e-2)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(rb, shifted, atol=1e-2)
