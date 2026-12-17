"""Unit tests for the reverse RTPLAN writer (``gen_plan``).

Covers beam-limiting devices (each present device is written from stored data at every
control point; an absent one produces no entry), beam numbering, which control points are
written and in what order, and that values the plan data does not state are written empty
or refused rather than defaulted.
"""

import json
import logging
from copy import deepcopy
from pathlib import Path

import pydicom
import pytest

from pyconvert.handlers.plan.plan_handler import Plan
from pyconvert.writers.gen_plan import _build_beam_dataset, create_dicom_plan


def _beam_with_asymx() -> dict:
    """A two-CP beam with an asymmetric ASYMX of [-50, 60] at both CPs.

    The value differs from a full [-200, 200] opening so a test can tell stored data from
    a default; MLCY/X/Y are absent (None).
    """
    return {
        "NumberOfControlPoints": 2,
        "LeafPairs": 1,
        "BeamType": "DYNAMIC",
        "BeamLimitingDeviceAngle": 0.0,
        "GantryAngles": [0.0, 180.0],
        "CumulativeMetersetWeights": [0.0, 1.0],
        "SourceToSurfaceDistances": [900.0, 900.0],
        "NominalBeamEnergy": "6MV",
        "Isocenter": [0.0, 0.0, 0.0],
        "MLCX": [[[-10.0, 10.0]], [[-9.0, 9.0]]],
        "MLCY": None,
        "ASYMX": [[-50.0, 60.0], [-50.0, 60.0]],
        "ASYMY": [[-20.0, 20.0], [-20.0, 20.0]],
        "X": None,
        "Y": None,
    }


def _beam_without_asymx() -> dict:
    """An Elekta-style two-CP beam: MLCX + ASYMY present, ASYMX (and MLCY/X/Y) absent."""
    return {
        "NumberOfControlPoints": 2,
        "LeafPairs": 1,
        "BeamType": "DYNAMIC",
        "BeamLimitingDeviceAngle": 0.0,
        "GantryAngles": [0.0, 180.0],
        "CumulativeMetersetWeights": [0.0, 1.0],
        "SourceToSurfaceDistances": [900.0, 900.0],
        "NominalBeamEnergy": "6MV",
        "Isocenter": [0.0, 0.0, 0.0],
        "MLCX": [[[-10.0, 10.0]], [[-9.0, 9.0]]],
        "MLCY": None,
        "ASYMX": None,
        "ASYMY": [[-20.0, 20.0], [-20.0, 20.0]],
        "X": None,
        "Y": None,
    }


def _devices_at(beam_ds, cp_index: int) -> dict[str, list[float]]:
    """Map RTBeamLimitingDeviceType -> LeafJawPositions at a control point."""
    cp = beam_ds.ControlPointSequence[cp_index]
    return {
        d.RTBeamLimitingDeviceType: [float(v) for v in d.LeafJawPositions]
        for d in cp.BeamLimitingDevicePositionSequence
    }


def test_build_beam_writes_asymx_from_stored_data_every_cp():
    """ASYMX is written from stored data at every CP, not as a [-200, 200] default."""
    beam_ds, _ = _build_beam_dataset(
        _beam_with_asymx(), beam_idx=0, base_beam_ds=None, leaf_pairs_fallback=1
    )

    cp0 = _devices_at(beam_ds, 0)
    cp1 = _devices_at(beam_ds, 1)

    # ASYMX present at both CPs with the stored asymmetric value.
    assert cp0["ASYMX"] == [-50.0, 60.0]
    assert cp1["ASYMX"] == [-50.0, 60.0]
    assert cp0["ASYMX"] != [-200.0, 200.0]

    # ASYMY and MLCX still round out the aperture at each CP.
    assert cp0["ASYMY"] == [-20.0, 20.0]
    assert "MLCX" in cp0 and "MLCX" in cp1


def test_build_beam_omits_absent_asymx_no_fabrication():
    """A beam without ASYMX yields no ASYMX entry at any CP; MLCY/X/Y (also None)
    likewise produce no entries."""
    beam_ds, _ = _build_beam_dataset(
        _beam_without_asymx(), beam_idx=0, base_beam_ds=None, leaf_pairs_fallback=1
    )

    for cp_index in range(beam_ds.NumberOfControlPoints):
        devices = _devices_at(beam_ds, cp_index)
        assert "ASYMX" not in devices
        assert "MLCY" not in devices
        assert "X" not in devices
        assert "Y" not in devices
        # The present devices are still written.
        assert "MLCX" in devices
        assert "ASYMY" in devices


def test_build_beam_synthesizes_device_sequence_for_present_devices_only():
    """The synthesized BeamLimitingDeviceSequence (no source beam) lists exactly the
    present devices: {MLCX, ASYMY} for a beam without ASYMX."""
    beam_ds, _ = _build_beam_dataset(
        _beam_without_asymx(), beam_idx=0, base_beam_ds=None, leaf_pairs_fallback=1
    )

    types = {d.RTBeamLimitingDeviceType for d in beam_ds.BeamLimitingDeviceSequence}
    assert types == {"MLCX", "ASYMY"}


# --- Beam numbers: written from the stored BeamNumber, never from the list position ---


def test_build_beam_writes_the_stored_beam_number():
    beam = _beam_with_asymx()
    beam["BeamNumber"] = 5

    beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert int(beam_ds.BeamNumber) == 5


def test_build_beam_without_stored_number_falls_back_to_position():
    beam_ds, _leaf_pairs = _build_beam_dataset(_beam_with_asymx(), 2, None, 0)

    assert int(beam_ds.BeamNumber) == 3


def _phantom_case_dir(dicom_filepath) -> Path:
    return dicom_filepath / "MrAlderson" / "Case1"


def _loaded_phantom_plan(dicom_filepath, treatment_beam_number: int, setup_beams_first: bool):
    """Load the phantom plan with its treatment beam renumbered / moved behind the setup beams."""
    ds = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])
    ds.BeamSequence[0].BeamNumber = treatment_beam_number
    ds.FractionGroupSequence[0].ReferencedBeamSequence[
        0
    ].ReferencedBeamNumber = treatment_beam_number
    if setup_beams_first:
        beams = list(ds.BeamSequence)
        ds.BeamSequence = [*beams[1:], beams[0]]
    plan = Plan()
    plan._load_dicom_file(ds)
    plan.preprocess(interpolate=False)
    return plan


def test_create_dicom_plan_keeps_beam_number_and_copies_the_matching_source_beam(
    dicom_filepath, tmp_path
):
    """Treatment beam number 5, listed after three setup beams in the source plan.

    The written plan must hold beam 5 (not 1), reference 5 in the fraction group, and be built
    from the treatment beam - a positional lookup would deep-copy the first setup beam instead.
    """
    plan = _loaded_phantom_plan(dicom_filepath, treatment_beam_number=5, setup_beams_first=True)
    rtstruct = sorted(_phantom_case_dir(dicom_filepath).glob("RS*.dcm"))[0]

    create_dicom_plan(plan=plan, output_dir=tmp_path, structure_set=rtstruct)

    written = pydicom.dcmread(tmp_path / "generated_rtplan.dcm")
    assert [int(beam.BeamNumber) for beam in written.BeamSequence] == [5]
    referenced = written.FractionGroupSequence[0].ReferencedBeamSequence
    assert [int(ref.ReferencedBeamNumber) for ref in referenced] == [5]
    beam = written.BeamSequence[0]
    assert str(beam.BeamName) == "1"  # the treatment beam's name, not a setup beam's (SB1_*)
    device_types = {str(d.RTBeamLimitingDeviceType) for d in beam.BeamLimitingDeviceSequence}
    assert "MLCX" in device_types
    assert int(beam.NumberOfControlPoints) == 76


def test_create_dicom_plan_rejects_duplicate_beam_numbers(dicom_filepath, tmp_path):
    plan = _loaded_phantom_plan(dicom_filepath, treatment_beam_number=1, setup_beams_first=False)
    beams = plan.processed_plan_info["BeamSequence"]
    plan.processed_plan_info["BeamSequence"] = [beams[0], deepcopy(beams[0])]
    rtstruct = sorted(_phantom_case_dir(dicom_filepath).glob("RS*.dcm"))[0]

    with pytest.raises(ValueError, match="Duplicate BeamNumber"):
        create_dicom_plan(plan=plan, output_dir=tmp_path, structure_set=rtstruct)


def test_create_dicom_plan_omits_source_to_surface_distance_the_source_did_not_state(
    dicom_filepath, tmp_path
):
    ds = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])
    for beam in ds.BeamSequence:
        for cp in beam.ControlPointSequence:
            if "SourceToSurfaceDistance" in cp:
                del cp.SourceToSurfaceDistance
    plan = Plan()
    plan._load_dicom_file(ds)
    plan.preprocess(interpolate=False)
    rtstruct = sorted(_phantom_case_dir(dicom_filepath).glob("RS*.dcm"))[0]

    create_dicom_plan(plan=plan, output_dir=tmp_path, structure_set=rtstruct)

    written = pydicom.dcmread(tmp_path / "generated_rtplan.dcm")
    control_points = written.BeamSequence[0].ControlPointSequence
    assert len(control_points) == 76
    assert not any("SourceToSurfaceDistance" in cp for cp in control_points)


@pytest.mark.parametrize("x_positions", [[-30.0, 40.0], [[-30.0, 40.0]]], ids=["flat", "nested"])
def test_build_beam_writes_symmetric_x_jaw_in_either_stored_shape(x_positions):
    """X/Y jaws are stored flat; older plan.json files hold them nested."""
    beam = _beam_with_asymx()
    beam["X"] = [x_positions, x_positions]

    beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    for cp_index in (0, 1):
        assert _devices_at(beam_ds, cp_index)["X"] == [-30.0, 40.0]


def test_build_beam_writes_a_non_integer_energy_back():
    beam = _beam_with_asymx()
    beam["NominalBeamEnergy"] = "2.5MV"

    beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert float(beam_ds.ControlPointSequence[0].NominalBeamEnergy) == 2.5


# --- Energy the plan does not state is not invented -----------------------------------


@pytest.mark.parametrize("stored", ["Unknown", None, "absent"])
def test_build_beam_writes_no_energy_when_the_plan_states_none(stored):
    """ "Unknown" (the reader's marker), None, or no entry: no NominalBeamEnergy tag, no 6 MV."""
    beam = _beam_with_asymx()
    if stored == "absent":
        beam.pop("NominalBeamEnergy", None)
    else:
        beam["NominalBeamEnergy"] = stored

    beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert not any("NominalBeamEnergy" in cp for cp in beam_ds.ControlPointSequence)


def test_build_beam_writes_a_stated_energy_at_every_control_point():
    beam = _beam_with_asymx()
    beam["NominalBeamEnergy"] = "10MV"

    beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert [float(cp.NominalBeamEnergy) for cp in beam_ds.ControlPointSequence] == [10.0, 10.0]


def test_create_dicom_plan_writes_a_plan_without_energy(dicom_filepath, tmp_path):
    """A source plan with no NominalBeamEnergy loads as None and is written without it."""
    ds = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])
    for beam in ds.BeamSequence:
        for cp in beam.ControlPointSequence:
            if "NominalBeamEnergy" in cp:
                del cp.NominalBeamEnergy
    plan = Plan()
    plan._load_dicom_file(ds)
    info = plan.preprocess(interpolate=False)
    assert info["BeamSequence"][0]["NominalBeamEnergy"] is None
    rtstruct = sorted(_phantom_case_dir(dicom_filepath).glob("RS*.dcm"))[0]

    create_dicom_plan(plan=plan, output_dir=tmp_path, structure_set=rtstruct)

    written = pydicom.dcmread(tmp_path / "generated_rtplan.dcm")
    control_points = written.BeamSequence[0].ControlPointSequence
    assert len(control_points) == 76
    assert not any("NominalBeamEnergy" in cp for cp in control_points)


# --- Final cumulative meterset weight is the last control point's weight -------------


@pytest.mark.parametrize("weights", [[0.0, 1.0], [0.0, 390.0]], ids=["normalised", "legacy"])
def test_build_beam_final_weight_equals_the_last_control_point_weight(weights):
    """1.0 for normalised weights; a plan.json from before the normalisation stays consistent."""
    beam = _beam_with_asymx()
    beam["CumulativeMetersetWeights"] = weights

    beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert float(beam_ds.FinalCumulativeMetersetWeight) == weights[-1]
    assert float(beam_ds.ControlPointSequence[-1].CumulativeMetersetWeight) == weights[-1]


def test_create_dicom_plan_normalises_a_source_plan_on_another_weight_scale(
    dicom_filepath, tmp_path
):
    """Source weights 0..390 (final 390): the written plan holds the same fractions, 0..1."""
    ds = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])
    beam = ds.BeamSequence[0]
    fractions = [float(cp.CumulativeMetersetWeight) for cp in beam.ControlPointSequence]
    for cp in beam.ControlPointSequence:
        cp.CumulativeMetersetWeight = float(cp.CumulativeMetersetWeight) * 390.0
    beam.FinalCumulativeMetersetWeight = 390.0
    plan = Plan()
    plan._load_dicom_file(ds)
    plan.preprocess(interpolate=False)
    rtstruct = sorted(_phantom_case_dir(dicom_filepath).glob("RS*.dcm"))[0]

    create_dicom_plan(plan=plan, output_dir=tmp_path, structure_set=rtstruct)

    written = pydicom.dcmread(tmp_path / "generated_rtplan.dcm").BeamSequence[0]
    assert float(written.FinalCumulativeMetersetWeight) == 1.0
    written_weights = [float(cp.CumulativeMetersetWeight) for cp in written.ControlPointSequence]
    assert written_weights == pytest.approx(fractions, abs=1e-9)
    referenced = pydicom.dcmread(tmp_path / "generated_rtplan.dcm").FractionGroupSequence[0]
    assert float(referenced.ReferencedBeamSequence[0].BeamMeterset) == 390.0  # MU unchanged


# --- The writer refuses a beam that is not a whole delivery -----------------------------


@pytest.mark.parametrize(
    "weights",
    [[0.1, 0.9], [0.0, 0.9], [0.1, 1.0]],
    ids=["both-ends-cut", "end-cut", "start-cut"],
)
def test_build_beam_refuses_weights_that_do_not_run_from_0_to_1(weights):
    beam = _beam_with_asymx()
    beam["CumulativeMetersetWeights"] = weights

    with pytest.raises(ValueError, match="whole delivery"):
        _build_beam_dataset(beam, 0, None, 0)


def test_build_beam_accepts_a_beam_that_delivers_nothing():
    """All-zero weights are a statement (no MU), not a truncated arc."""
    beam = _beam_with_asymx()
    beam["CumulativeMetersetWeights"] = [0.0, 0.0]

    beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert float(beam_ds.FinalCumulativeMetersetWeight) == 0.0


def _interpolated_phantom_plan(dicom_filepath, **interpolation) -> Plan:
    ds = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])
    plan = Plan()
    plan._load_dicom_file(ds)
    plan.preprocess(interpolate=True, **interpolation)
    return plan


def test_create_dicom_plan_refuses_a_plan_sampled_on_part_of_its_arc(dicom_filepath, tmp_path):
    """Angles 250..350 cover part of the 210 -> 150 arc: no RTPLAN may claim the full MU for it."""
    plan = _interpolated_phantom_plan(dicom_filepath, angles=[250.0, 300.0, 350.0])
    rtstruct = sorted(_phantom_case_dir(dicom_filepath).glob("RS*.dcm"))[0]

    with pytest.raises(ValueError, match="whole delivery"):
        create_dicom_plan(plan=plan, output_dir=tmp_path, structure_set=rtstruct)

    assert not (tmp_path / "generated_rtplan.dcm").exists()


def test_create_dicom_plan_writes_a_plan_interpolated_in_a_containing_window(
    dicom_filepath, tmp_path
):
    plan = _interpolated_phantom_plan(
        dicom_filepath, spacing_deg=2.0, start_angle=181.0, stop_angle=179.0
    )
    rtstruct = sorted(_phantom_case_dir(dicom_filepath).glob("RS*.dcm"))[0]

    create_dicom_plan(plan=plan, output_dir=tmp_path, structure_set=rtstruct)

    written = pydicom.dcmread(tmp_path / "generated_rtplan.dcm").BeamSequence[0]
    weights = [float(cp.CumulativeMetersetWeight) for cp in written.ControlPointSequence]
    assert weights[0] == 0.0 and weights[-1] == pytest.approx(1.0)
    assert float(written.FinalCumulativeMetersetWeight) == pytest.approx(1.0)


# --- The writer writes the delivery, not the padding of a pinned window -----------------


def _padded_beam(weights: list[float]) -> dict:
    """A five-position frame: padding, three positions on the arc, padding.

    Every per-control-point list holds a distinct value per position, so a test can tell
    which stored position a written control point came from.
    """
    return {
        "NumberOfControlPoints": 5,
        "LeafPairs": 1,
        "LeafPositionBoundaries": {"MLCX": [-2.5, 2.5]},
        "BeamType": "DYNAMIC",
        "PrimaryDosimeterUnit": "MU",
        "RadiationType": "PHOTON",
        "TreatmentMachineName": "TestLinac",
        "SourceAxisDistance": 1000.0,
        "BeamLimitingDeviceAngle": 0.0,
        "GantryAngles": [0.0, 10.0, 20.0, 30.0, 40.0],
        "CumulativeMetersetWeights": weights,
        "IsActive": [False, True, True, True, False],
        "SourceToSurfaceDistances": [900.0, 901.0, 902.0, 903.0, 904.0],
        "NominalBeamEnergy": "6MV",
        "Isocenter": [1.0, 2.0, 3.0],
        "MLCX": [[[-10.0 - i, 10.0 + i]] for i in range(5)],
        "MLCY": None,
        "ASYMX": [[-50.0 - i, 60.0 + i] for i in range(5)],
        "ASYMY": [[-20.0, 20.0] for _ in range(5)],
        "X": None,
        "Y": None,
    }


def _gantry_angles(beam_ds) -> list[float]:
    return [float(cp.GantryAngle) for cp in beam_ds.ControlPointSequence]


def test_build_beam_drops_inactive_padding_and_keeps_each_control_points_own_data():
    """Arc ends on the grid (weights 0 and 1 are active): the padding carries no delivery."""
    beam_ds, _leaf_pairs = _build_beam_dataset(_padded_beam([0.0, 0.0, 0.5, 1.0, 1.0]), 0, None, 0)

    assert int(beam_ds.NumberOfControlPoints) == 3
    assert _gantry_angles(beam_ds) == [10.0, 20.0, 30.0]
    assert [int(cp.ControlPointIndex) for cp in beam_ds.ControlPointSequence] == [0, 1, 2]
    weights = [float(cp.CumulativeMetersetWeight) for cp in beam_ds.ControlPointSequence]
    assert weights == [0.0, 0.5, 1.0]
    # Each written control point carries the data of its stored position, not of its index.
    assert _devices_at(beam_ds, 0)["ASYMX"] == [-51.0, 61.0]
    assert _devices_at(beam_ds, 2)["ASYMX"] == [-53.0, 63.0]
    assert float(beam_ds.ControlPointSequence[2].SourceToSurfaceDistance) == 903.0
    # First-control-point-only attributes sit on the first written control point.
    assert [float(v) for v in beam_ds.ControlPointSequence[0].IsocenterPosition] == [1.0, 2.0, 3.0]
    assert "IsocenterPosition" not in beam_ds.ControlPointSequence[1]


def test_build_beam_keeps_the_padding_next_to_an_arc_end_that_is_off_the_grid(caplog):
    """Active weights 0.1 .. 0.9: without the neighbouring padding 20 % of the MU is lost."""
    with caplog.at_level(logging.WARNING, logger="pyconvert.writers.gen_plan"):
        beam_ds, _leaf_pairs = _build_beam_dataset(
            _padded_beam([0.0, 0.1, 0.5, 0.9, 1.0]), 0, None, 0
        )

    assert _gantry_angles(beam_ds) == [0.0, 10.0, 20.0, 30.0, 40.0]
    weights = [float(cp.CumulativeMetersetWeight) for cp in beam_ds.ControlPointSequence]
    assert weights[0] == 0.0 and weights[-1] == 1.0
    assert float(beam_ds.FinalCumulativeMetersetWeight) == 1.0
    assert any("does not lie on the interpolation grid" in r.getMessage() for r in caplog.records)


def test_build_beam_keeps_padding_only_at_the_end_that_needs_it(caplog):
    with caplog.at_level(logging.WARNING, logger="pyconvert.writers.gen_plan"):
        beam_ds, _leaf_pairs = _build_beam_dataset(
            _padded_beam([0.0, 0.0, 0.5, 0.9, 1.0]), 0, None, 0
        )

    assert _gantry_angles(beam_ds) == [10.0, 20.0, 30.0, 40.0]


def test_build_beam_without_inactive_control_points_is_written_whole(caplog):
    beam = _padded_beam([0.0, 0.25, 0.5, 0.75, 1.0])
    beam["IsActive"] = [True] * 5

    with caplog.at_level(logging.WARNING, logger="pyconvert.writers.gen_plan"):
        beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert _gantry_angles(beam_ds) == [0.0, 10.0, 20.0, 30.0, 40.0]
    assert not caplog.records


def test_build_beam_with_no_active_control_point_is_refused():
    beam = _padded_beam([0.0, 0.0, 0.0, 0.0, 0.0])
    beam["IsActive"] = [False] * 5

    with pytest.raises(ValueError, match="no control point is active"):
        _build_beam_dataset(beam, 0, None, 0)


def test_build_beam_with_too_few_is_active_flags_is_refused():
    beam = _padded_beam([0.0, 0.0, 0.5, 1.0, 1.0])
    beam["IsActive"] = [False, True, True]

    with pytest.raises(ValueError, match="IsActive has 3 entries for 5 control points"):
        _build_beam_dataset(beam, 0, None, 0)


def _written_phantom_beam(dicom_filepath, tmp_path, **interpolation):
    """Interpolate the phantom plan, write it, and return (plan-info beam, written beam, MU)."""
    plan = _interpolated_phantom_plan(dicom_filepath, **interpolation)
    rtstruct = sorted(_phantom_case_dir(dicom_filepath).glob("RS*.dcm"))[0]
    create_dicom_plan(plan=plan, output_dir=tmp_path, structure_set=rtstruct)
    written = pydicom.dcmread(tmp_path / "generated_rtplan.dcm")
    meterset = float(written.FractionGroupSequence[0].ReferencedBeamSequence[0].BeamMeterset)
    return plan.processed_plan_info["BeamSequence"][0], written.BeamSequence[0], meterset


def test_create_dicom_plan_writes_the_real_arc_of_a_window_padded_plan(dicom_filepath, tmp_path):
    """Window 180 -> 180 at 10 deg: both arc ends (210, 150) lie on the grid."""
    info, written, meterset = _written_phantom_beam(
        dicom_filepath, tmp_path, spacing_deg=10.0, start_angle=180.0, stop_angle=180.0
    )

    active_angles = [g for g, on in zip(info["GantryAngles"], info["IsActive"], strict=True) if on]
    assert len(info["GantryAngles"]) == 37 and len(active_angles) == 31  # 6 padding positions
    assert _gantry_angles(written) == pytest.approx(active_angles)
    assert _gantry_angles(written)[0] == 210.0 and _gantry_angles(written)[-1] == 150.0
    weights = [float(cp.CumulativeMetersetWeight) for cp in written.ControlPointSequence]
    assert weights[0] == 0.0 and weights[-1] == pytest.approx(1.0)
    assert meterset == 390.0


def test_create_dicom_plan_keeps_the_whole_meterset_when_the_arc_ends_are_off_the_grid(
    dicom_filepath, tmp_path
):
    """Window 181 -> 179 at 2 deg: the grid (181, 183, ...) misses 210 and 150.

    The active control points run 211 -> 149 with weights 0.004 -> 0.996; the written arc
    is closed on the neighbouring grid angles 209 and 151 so no MU is cut off.
    """
    info, written, meterset = _written_phantom_beam(
        dicom_filepath, tmp_path, spacing_deg=2.0, start_angle=181.0, stop_angle=179.0
    )

    assert sum(info["IsActive"]) == 150
    assert int(written.NumberOfControlPoints) == 152
    assert _gantry_angles(written)[0] == 209.0 and _gantry_angles(written)[-1] == 151.0
    weights = [float(cp.CumulativeMetersetWeight) for cp in written.ControlPointSequence]
    assert weights[0] == 0.0 and weights[-1] == pytest.approx(1.0)
    assert all(a <= b + 1e-12 for a, b in zip(weights, weights[1:], strict=False))
    assert meterset == 390.0


# --- The writer writes control points in delivery order ---------------------------------


def _angle_ordered_beam(
    gantry_angles: list[float], weights: list[float], is_active: list[bool]
) -> dict:
    """A beam stored as a 0 -> 0 full-circle frame, every list distinct per position."""
    count = len(gantry_angles)
    return {
        "NumberOfControlPoints": count,
        "LeafPairs": 1,
        "BeamType": "DYNAMIC",
        "BeamLimitingDeviceAngle": 0.0,
        "GantryAngles": gantry_angles,
        "CumulativeMetersetWeights": weights,
        "IsActive": is_active,
        "SourceToSurfaceDistances": [900.0 + i for i in range(count)],
        "NominalBeamEnergy": "6MV",
        "Isocenter": [0.0, 0.0, 0.0],
        "MLCX": [[[-10.0 - i, 10.0 + i]] for i in range(count)],
        "MLCY": None,
        "ASYMX": [[-50.0 - i, 60.0 + i] for i in range(count)],
        "ASYMY": [[-20.0, 20.0] for _ in range(count)],
        "X": None,
        "Y": None,
    }


def test_build_beam_restores_delivery_order_of_a_frame_that_starts_inside_the_arc():
    """Arc 180 -> 90 through 0, stored as a 0 -> 0 frame at 90 deg: 0, 90, 180, 270, 0."""
    beam = _angle_ordered_beam(
        [0.0, 90.0, 180.0, 270.0, 0.0],
        [2 / 3, 1.0, 0.0, 1 / 3, 2 / 3],
        [True, True, True, True, True],
    )

    beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert _gantry_angles(beam_ds) == [180.0, 270.0, 0.0, 90.0]  # 0 deg written once
    weights = [float(cp.CumulativeMetersetWeight) for cp in beam_ds.ControlPointSequence]
    assert weights == pytest.approx([0.0, 1 / 3, 2 / 3, 1.0])
    assert [int(cp.ControlPointIndex) for cp in beam_ds.ControlPointSequence] == [0, 1, 2, 3]
    # The data moved with its control point: stored position 2 (180 deg) is written first.
    assert _devices_at(beam_ds, 0)["ASYMX"] == [-52.0, 62.0]
    assert float(beam_ds.ControlPointSequence[3].SourceToSurfaceDistance) == 901.0
    assert "IsocenterPosition" in beam_ds.ControlPointSequence[0]


def test_build_beam_restores_delivery_order_and_drops_the_padding_in_the_gap():
    """Same arc at 45 deg: the one off-arc position (135 deg) is padding between end and start."""
    beam = _angle_ordered_beam(
        [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0, 0.0],
        [4 / 6, 5 / 6, 1.0, 1.0, 0.0, 1 / 6, 2 / 6, 3 / 6, 4 / 6],
        [True, True, True, False, True, True, True, True, True],
    )

    beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert _gantry_angles(beam_ds) == [180.0, 225.0, 270.0, 315.0, 0.0, 45.0, 90.0]
    weights = [float(cp.CumulativeMetersetWeight) for cp in beam_ds.ControlPointSequence]
    assert weights == pytest.approx([i / 6 for i in range(7)])


def test_build_beam_refuses_weights_that_decrease_more_than_once():
    """Two drops: no starting point makes this one delivery."""
    beam = _angle_ordered_beam(
        [0.0, 60.0, 120.0, 180.0, 240.0, 300.0],
        [0.5, 1.0, 0.0, 0.6, 0.2, 0.5],
        [True] * 6,
    )

    with pytest.raises(ValueError, match="decreases at more than one control point"):
        _build_beam_dataset(beam, 0, None, 0)


def _leaf_positions(beam_ds) -> list[list[float]]:
    return [
        [
            float(v)
            for device in cp.BeamLimitingDevicePositionSequence
            if device.RTBeamLimitingDeviceType == "MLCX"
            for v in device.LeafJawPositions
        ]
        for cp in beam_ds.ControlPointSequence
    ]


def test_create_dicom_plan_writes_the_same_arc_whatever_the_frames_start_angle(
    dicom_filepath, tmp_path
):
    """Frames 0 -> 0 and 180 -> 180 at 10 deg sample the same angles of the 210 -> 150 arc.

    0 -> 0 starts inside the arc (stored in angle order, weights 0.50 .. 1, 0 .. 0.50);
    180 -> 180 contains it in order. Both must be written as the same delivery.
    """
    inside_dir, around_dir = tmp_path / "inside", tmp_path / "around"
    inside_dir.mkdir()
    around_dir.mkdir()
    info, inside, meterset = _written_phantom_beam(
        dicom_filepath, inside_dir, spacing_deg=10.0, start_angle=0.0, stop_angle=0.0
    )
    _info, around, _meterset = _written_phantom_beam(
        dicom_filepath, around_dir, spacing_deg=10.0, start_angle=180.0, stop_angle=180.0
    )

    assert info["GantryAngles"][0] == 0.0 and info["CumulativeMetersetWeights"][0] > 0.4
    assert int(inside.NumberOfControlPoints) == 31
    assert _gantry_angles(inside)[0] == 210.0 and _gantry_angles(inside)[-1] == 150.0
    weights = [float(cp.CumulativeMetersetWeight) for cp in inside.ControlPointSequence]
    assert weights[0] == 0.0 and weights[-1] == pytest.approx(1.0)
    assert all(a <= b + 1e-12 for a, b in zip(weights, weights[1:], strict=False))
    assert meterset == 390.0
    assert _gantry_angles(inside) == pytest.approx(_gantry_angles(around))
    assert weights == pytest.approx(
        [float(cp.CumulativeMetersetWeight) for cp in around.ControlPointSequence], abs=1e-9
    )
    for got, expected in zip(_leaf_positions(inside), _leaf_positions(around), strict=True):
        assert len(got) == 160  # 80 leaf pairs, both banks
        assert got == pytest.approx(expected, abs=1e-9)


def test_create_dicom_plan_frame_starting_inside_the_arc_with_ends_off_the_grid(
    dicom_filepath, tmp_path
):
    """Frame 0 -> 0 at 7 deg: 210 is on the grid, 150 is not (147, then 154 as padding)."""
    _info, written, meterset = _written_phantom_beam(
        dicom_filepath, tmp_path, spacing_deg=7.0, start_angle=0.0, stop_angle=0.0
    )

    angles = _gantry_angles(written)
    assert angles[0] == 210.0 and angles[-1] == 154.0
    assert angles.count(0.0) == 1
    weights = [float(cp.CumulativeMetersetWeight) for cp in written.ControlPointSequence]
    assert weights[0] == 0.0 and weights[-1] == pytest.approx(1.0)
    assert all(a <= b + 1e-12 for a, b in zip(weights, weights[1:], strict=False))
    assert meterset == 390.0


# --- The writer writes the stored couch angle --------------------------------------------


@pytest.mark.parametrize(
    ("stored", "written"),
    [(15.0, 15.0), (345.5, 345.5), (0.0, 0.0), (None, 0.0), ("absent", 0.0)],
)
def test_build_beam_writes_the_stored_couch_angle(stored, written):
    """A value is written as stored; a beam that states none gets the 0 DICOM requires."""
    beam = _beam_with_asymx()
    if stored != "absent":
        beam["PatientSupportAngle"] = stored

    beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert float(beam_ds.ControlPointSequence[0].PatientSupportAngle) == written
    assert "PatientSupportAngle" not in beam_ds.ControlPointSequence[1]


def test_create_dicom_plan_round_trips_a_non_coplanar_beam(dicom_filepath, tmp_path):
    """Source couch 15 deg: the written RTPLAN must not describe a coplanar beam."""
    ds = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])
    ds.BeamSequence[0].ControlPointSequence[0].PatientSupportAngle = 15.0
    plan = Plan()
    plan._load_dicom_file(ds)
    plan.preprocess(interpolate=False)
    rtstruct = sorted(_phantom_case_dir(dicom_filepath).glob("RS*.dcm"))[0]

    create_dicom_plan(plan=plan, output_dir=tmp_path, structure_set=rtstruct)

    written = pydicom.dcmread(tmp_path / "generated_rtplan.dcm").BeamSequence[0]
    assert float(written.ControlPointSequence[0].PatientSupportAngle) == 15.0


# --- Patient setup: the stated position, never an invented one -----------------------------


def _phantom_plan_with_positions(dicom_filepath, positions: list) -> Plan:
    """The phantom plan with one treatment beam per given position (``...`` = key removed)."""
    ds = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])
    treatment, setup_beams = ds.BeamSequence[0], list(ds.BeamSequence[1:])
    beams, references = [], []
    for index, _position in enumerate(positions):
        beam = deepcopy(treatment)
        beam.BeamNumber = index + 1
        beam.ReferencedPatientSetupNumber = 7  # a number the written plan will not contain
        beams.append(beam)
        reference = deepcopy(ds.FractionGroupSequence[0].ReferencedBeamSequence[0])
        reference.ReferencedBeamNumber = index + 1
        references.append(reference)
    ds.BeamSequence = [*beams, *setup_beams]
    ds.FractionGroupSequence[0].ReferencedBeamSequence = [
        *references,
        *list(ds.FractionGroupSequence[0].ReferencedBeamSequence[1:]),
    ]
    plan = Plan()
    plan._load_dicom_file(ds)
    plan.preprocess(interpolate=False)
    for beam_info, position in zip(
        plan.processed_plan_info["BeamSequence"], positions, strict=True
    ):
        if position is ...:
            beam_info.pop("PatientPosition", None)
        else:
            beam_info["PatientPosition"] = position
    return plan


def _written_plan(dicom_filepath, tmp_path, positions: list) -> pydicom.Dataset:
    plan = _phantom_plan_with_positions(dicom_filepath, positions)
    rtstruct = sorted(_phantom_case_dir(dicom_filepath).glob("RS*.dcm"))[0]
    create_dicom_plan(plan=plan, output_dir=tmp_path, structure_set=rtstruct)
    return pydicom.dcmread(tmp_path / "generated_rtplan.dcm")


def _setups(written: pydicom.Dataset) -> dict[int, pydicom.Dataset]:
    return {int(setup.PatientSetupNumber): setup for setup in written.PatientSetupSequence}


@pytest.mark.parametrize("position", ["HFS", "HFP", "FFS"])
def test_create_dicom_plan_writes_the_stated_patient_position(dicom_filepath, tmp_path, position):
    written = _written_plan(dicom_filepath, tmp_path, [position])

    setups = _setups(written)
    assert list(setups) == [1]
    assert setups[1].PatientPosition == position
    assert "PatientAdditionalPosition" not in setups[1]
    # The beam points at the written setup, not at the source's setup number 7.
    assert int(written.BeamSequence[0].ReferencedPatientSetupNumber) == 1


@pytest.mark.parametrize(
    "position", [None, "Unknown", "", ...], ids=["null", "legacy", "empty", "absent"]
)
def test_create_dicom_plan_does_not_invent_a_patient_position(
    dicom_filepath, tmp_path, caplog, position
):
    """Unknown is written as unknown (and said once), not as head-first supine."""
    with caplog.at_level(logging.WARNING, logger="pyconvert.writers.gen_plan"):
        written = _written_plan(dicom_filepath, tmp_path, [position])

    setup = _setups(written)[1]
    assert "PatientPosition" not in setup
    assert setup.PatientAdditionalPosition == "UNKNOWN"
    assert int(written.BeamSequence[0].ReferencedPatientSetupNumber) == 1
    assert sum("no patient position" in r.getMessage() for r in caplog.records) == 1


def test_create_dicom_plan_keeps_beams_with_different_positions_apart(dicom_filepath, tmp_path):
    """Three beams, two positions: two setups, each beam referencing its own."""
    written = _written_plan(dicom_filepath, tmp_path, ["HFS", "HFP", "HFS"])

    setups = _setups(written)
    assert {number: setup.PatientPosition for number, setup in setups.items()} == {
        1: "HFS",
        2: "HFP",
    }
    assert [int(beam.ReferencedPatientSetupNumber) for beam in written.BeamSequence] == [1, 2, 1]


# --- Gantry rotation direction: none after the last control point -------------------------


def _directions(beam_ds) -> list[str]:
    return [str(cp.GantryRotationDirection) for cp in beam_ds.ControlPointSequence]


@pytest.mark.parametrize(
    ("stored", "written"),
    [
        ("CW", ["CW", "NONE"]),
        ("CC", ["CC", "NONE"]),
        ("NONE", ["NONE", "NONE"]),
        (None, ["NONE", "NONE"]),
    ],
)
def test_build_beam_states_no_rotation_on_the_last_control_point(stored, written):
    """The direction describes the segment after a control point; none follows the last."""
    beam = _beam_with_asymx()
    beam["GantryRotationDirection"] = stored

    beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert _directions(beam_ds) == written


def test_build_beam_last_written_control_point_of_a_padded_beam_states_no_rotation():
    """The last written control point counts, not the last stored one (padding is dropped)."""
    beam = _padded_beam([0.0, 0.0, 0.5, 1.0, 1.0])
    beam["GantryRotationDirection"] = "CW"

    beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert _directions(beam_ds) == ["CW", "CW", "NONE"]


def test_create_dicom_plan_writes_the_rotation_directions_of_the_source(dicom_filepath, tmp_path):
    """Phantom arc: CW on 75 control points, NONE on the last, in the source and written back."""
    source = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])
    plan = Plan()
    plan._load_dicom_file(source)
    plan.preprocess(interpolate=False)
    rtstruct = sorted(_phantom_case_dir(dicom_filepath).glob("RS*.dcm"))[0]

    create_dicom_plan(plan=plan, output_dir=tmp_path, structure_set=rtstruct)

    written = pydicom.dcmread(tmp_path / "generated_rtplan.dcm").BeamSequence[0]
    assert _directions(written) == _directions(source.BeamSequence[0])
    assert _directions(written)[-2:] == ["CW", "NONE"]


# --- Beam energy: megavolt for photons, megaelectronvolt for particles ---------------------


@pytest.mark.parametrize(
    ("stored", "written"),
    [("6MV", 6.0), ("2.5MV", 2.5), ("9MeV", 9.0), ("12.5MeV", 12.5), (" 18MV ", 18.0), (15, 15.0)],
)
def test_build_beam_reads_the_energy_back_whatever_its_unit(stored, written):
    beam = _beam_with_asymx()
    beam["NominalBeamEnergy"] = stored

    beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert float(beam_ds.ControlPointSequence[0].NominalBeamEnergy) == written


# --- Leaf position boundaries: the stored values, or empty - never a guess -----------------

_PYCONVERT_WRITER_LOGGER = "pyconvert.writers.gen_plan"


def _mlcx(beam_ds) -> pydicom.Dataset:
    return next(
        d for d in beam_ds.BeamLimitingDeviceSequence if d.RTBeamLimitingDeviceType == "MLCX"
    )


def _uneven_boundaries(leaf_pairs: int = 80) -> list[float]:
    """Boundaries of a leaf bank with 10 mm outer and 2.5 mm inner leaves (not evenly spaced)."""
    widths = [10.0] * 10 + [2.5] * (leaf_pairs - 20) + [10.0] * 10
    boundaries = [-sum(widths) / 2]
    for width in widths:
        boundaries.append(boundaries[-1] + width)
    return boundaries


def test_build_beam_writes_the_stored_leaf_boundaries():
    beam = _beam_with_asymx()  # one leaf pair
    beam["LeafPositionBoundaries"] = {"MLCX": [-2.5, 7.5]}

    beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert [float(v) for v in _mlcx(beam_ds).LeafPositionBoundaries] == [-2.5, 7.5]
    jaws = [d for d in beam_ds.BeamLimitingDeviceSequence if d.RTBeamLimitingDeviceType != "MLCX"]
    assert jaws and all("LeafPositionBoundaries" not in d for d in jaws)


@pytest.mark.parametrize("stored", [..., None, {}, {"MLCY": [-2.5, 7.5]}, {"MLCX": None}])
def test_build_beam_without_stored_leaf_boundaries_writes_them_empty_and_warns(stored, caplog):
    """Not stored (``...`` = key absent): the attribute is present and empty, with a warning."""
    beam = _beam_with_asymx()
    if stored is not ...:
        beam["LeafPositionBoundaries"] = stored

    with caplog.at_level(logging.WARNING, logger=_PYCONVERT_WRITER_LOGGER):
        beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    device = _mlcx(beam_ds)
    assert "LeafPositionBoundaries" in device
    assert device["LeafPositionBoundaries"].VM == 0  # empty, not a -200..200 guess
    warnings = [
        r.getMessage()
        for r in caplog.records
        if r.name == _PYCONVERT_WRITER_LOGGER and "leaf position boundaries" in r.getMessage()
    ]
    assert len(warnings) == 1
    assert "no leaf position boundaries are stored for MLCX" in warnings[0]


@pytest.mark.parametrize(
    ("stored", "message"),
    [
        ({"MLCX": [-5.0, 0.0, 5.0]}, "1 leaf pairs but 3 stored leaf position boundaries"),
        ({"MLCX": [-5.0]}, "1 leaf pairs but 1 stored leaf position boundaries"),
        ({"MLCX": []}, "1 leaf pairs but 0 stored leaf position boundaries"),
        ({"MLCX": [-5.0, float("nan")]}, "not a finite number"),
        ({"MLCX": [-5.0, float("inf")]}, "not a finite number"),
        ([-5.0, 5.0], "must map a device type"),
    ],
)
def test_build_beam_refuses_leaf_boundaries_that_cannot_be_right(stored, message):
    beam = _beam_with_asymx()
    beam["LeafPositionBoundaries"] = stored

    with pytest.raises(ValueError, match=message):
        _build_beam_dataset(beam, 0, None, 0)


def _phantom_plan_from_json_alone(dicom_filepath, boundaries: list[float] | None) -> Plan:
    """The phantom plan with the given MLCX boundaries, reloaded from its JSON (no DICOM)."""
    source = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])
    device = _mlcx(source.BeamSequence[0])
    device.LeafPositionBoundaries = boundaries
    plan = Plan()
    plan._load_dicom_file(source)
    plan_info = json.loads(json.dumps(plan.preprocess(interpolate=False)))
    reloaded = Plan.from_json(plan_dict=plan_info)
    assert reloaded.dcm_plan is None  # nothing to deep-copy the leaf geometry from
    reloaded.preprocess(interpolate=False)
    return reloaded


def test_plan_written_from_plan_json_alone_carries_the_source_leaf_boundaries(
    dicom_filepath, tmp_path
):
    """Unevenly spaced leaves: DICOM -> plan.json -> DICOM keeps every boundary."""
    expected = _uneven_boundaries()
    plan = _phantom_plan_from_json_alone(dicom_filepath, expected)
    rtstruct = sorted(_phantom_case_dir(dicom_filepath).glob("RS*.dcm"))[0]

    create_dicom_plan(plan=plan, output_dir=tmp_path, structure_set=rtstruct)

    written = pydicom.dcmread(tmp_path / "generated_rtplan.dcm")
    device = _mlcx(written.BeamSequence[0])
    assert int(device.NumberOfLeafJawPairs) == 80
    assert [float(v) for v in device.LeafPositionBoundaries] == expected
    reread = Plan()
    reread._load_dicom_file(written)
    assert reread.preprocess(interpolate=False)["BeamSequence"][0]["LeafPositionBoundaries"] == {
        "MLCX": expected
    }


def test_plan_written_without_stored_boundaries_reads_back_as_not_stated(dicom_filepath, tmp_path):
    """Source states no boundaries: written empty, and loaded again as not stated."""
    plan = _phantom_plan_from_json_alone(dicom_filepath, None)
    rtstruct = sorted(_phantom_case_dir(dicom_filepath).glob("RS*.dcm"))[0]

    create_dicom_plan(plan=plan, output_dir=tmp_path, structure_set=rtstruct)

    written = pydicom.dcmread(tmp_path / "generated_rtplan.dcm")
    device = _mlcx(written.BeamSequence[0])
    assert "LeafPositionBoundaries" in device
    assert device["LeafPositionBoundaries"].VM == 0
    reread = Plan()
    reread._load_dicom_file(written)
    assert reread.preprocess(interpolate=False)["BeamSequence"][0]["LeafPositionBoundaries"] == {}


def test_plan_written_with_its_source_dicom_keeps_the_source_leaf_boundaries(
    dicom_filepath, tmp_path
):
    """A plan loaded from DICOM is deep-copied on writing; its boundaries stay the source's."""
    source = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])
    expected = _uneven_boundaries()
    _mlcx(source.BeamSequence[0]).LeafPositionBoundaries = expected
    plan = Plan()
    plan._load_dicom_file(source)
    plan.preprocess(interpolate=False)
    rtstruct = sorted(_phantom_case_dir(dicom_filepath).glob("RS*.dcm"))[0]

    create_dicom_plan(plan=plan, output_dir=tmp_path, structure_set=rtstruct)

    written = pydicom.dcmread(tmp_path / "generated_rtplan.dcm")
    assert [float(v) for v in _mlcx(written.BeamSequence[0]).LeafPositionBoundaries] == expected


# --- Values the plan data does not state are written empty or refused, never defaulted ------


def _json_only_plan(dicom_filepath, edit=None) -> Plan:
    """The phantom plan reloaded from its JSON (no source DICOM), after ``edit(plan_info)``."""
    source = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])
    plan = Plan()
    plan._load_dicom_file(source)
    plan_info = json.loads(json.dumps(plan.preprocess(interpolate=False)))
    if edit is not None:
        edit(plan_info)
    reloaded = Plan.from_json(plan_dict=plan_info)
    assert reloaded.dcm_plan is None
    reloaded.preprocess(interpolate=False)
    return reloaded


def _write(plan: Plan, dicom_filepath, tmp_path) -> pydicom.Dataset:
    rtstruct = sorted(_phantom_case_dir(dicom_filepath).glob("RS*.dcm"))[0]
    create_dicom_plan(plan=plan, output_dir=tmp_path, structure_set=rtstruct)
    return pydicom.dcmread(tmp_path / "generated_rtplan.dcm")


def _empty_warnings(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == _PYCONVERT_WRITER_LOGGER and "written empty (not invented)" in r.getMessage()
    ]


def test_plan_written_from_plan_json_alone_states_what_the_source_states(dicom_filepath, tmp_path):
    """Phantom: every value the writer could default comes out as the source has it."""
    source = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])
    source_beam = source.BeamSequence[0]

    written = _write(_json_only_plan(dicom_filepath), dicom_filepath, tmp_path)

    beam = written.BeamSequence[0]
    assert beam.BeamType == source_beam.BeamType
    assert beam.RadiationType == source_beam.RadiationType
    assert beam.TreatmentMachineName == source_beam.TreatmentMachineName
    assert float(beam.SourceAxisDistance) == float(source_beam.SourceAxisDistance)
    first, source_first = beam.ControlPointSequence[0], source_beam.ControlPointSequence[0]
    assert [float(v) for v in first.IsocenterPosition] == [
        float(v) for v in source_first.IsocenterPosition
    ]
    assert first.IsocenterPosition != [0.0, 0.0, 0.0]
    assert float(first.BeamLimitingDeviceAngle) == float(source_first.BeamLimitingDeviceAngle)
    group, source_group = written.FractionGroupSequence[0], source.FractionGroupSequence[0]
    assert int(group.NumberOfFractionsPlanned) == int(source_group.NumberOfFractionsPlanned) == 20
    assert float(group.ReferencedBeamSequence[0].BeamMeterset) == 390.0


@pytest.mark.parametrize("key", ["BeamType", "BeamLimitingDeviceAngle", "Isocenter"])
@pytest.mark.parametrize("state", ["absent", "none"])
def test_build_beam_refuses_a_beam_without_a_value_it_cannot_be_written_without(key, state):
    beam = _beam_with_asymx()
    if state == "absent":
        del beam[key]
    else:
        beam[key] = None

    with pytest.raises(ValueError, match=f"Beam 1: {key} is not stated in the plan data"):
        _build_beam_dataset(beam, 0, None, 0)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("Isocenter", [1.0, 2.0], "Isocenter must be three finite numbers"),
        ("Isocenter", [1.0, float("nan"), 3.0], "Isocenter must be three finite numbers"),
        ("BeamLimitingDeviceAngle", float("nan"), "BeamLimitingDeviceAngle is not a finite"),
        ("BeamType", " ", "BeamType is not stated"),
        ("SourceAxisDistance", 0.0, "SourceAxisDistance must be a positive number"),
        ("SourceAxisDistance", -1000.0, "SourceAxisDistance must be a positive number"),
        ("SourceAxisDistance", float("inf"), "SourceAxisDistance must be a positive number"),
    ],
)
def test_build_beam_refuses_values_that_cannot_be_right(key, value, message):
    beam = _beam_with_asymx()
    beam[key] = value

    with pytest.raises(ValueError, match=message):
        _build_beam_dataset(beam, 0, None, 0)


def test_build_beam_writes_the_stated_isocenter_and_collimator_angle():
    beam = _beam_with_asymx()
    beam["Isocenter"] = [5.25, -174.5, -608.75]
    beam["BeamLimitingDeviceAngle"] = 12.5

    beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    first = beam_ds.ControlPointSequence[0]
    assert [float(v) for v in first.IsocenterPosition] == [5.25, -174.5, -608.75]
    assert float(first.BeamLimitingDeviceAngle) == 12.5


@pytest.mark.parametrize("not_stated", [..., None, ""])
def test_build_beam_writes_unstated_optional_values_empty_and_names_them_once(not_stated, caplog):
    """``...`` = key absent. Radiation type, machine name and SAD: empty tags, one warning."""
    beam = _beam_with_asymx()
    for key in ("RadiationType", "TreatmentMachineName", "SourceAxisDistance"):
        if not_stated is ...:
            beam.pop(key, None)
        else:
            beam[key] = not_stated

    with caplog.at_level(logging.WARNING, logger=_PYCONVERT_WRITER_LOGGER):
        beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    for keyword in ("RadiationType", "TreatmentMachineName", "SourceAxisDistance"):
        assert keyword in beam_ds  # the tag is there ...
        assert beam_ds[keyword].VM == 0  # ... with no value (not PHOTON / Unknown / 1000)
    warnings = _empty_warnings(caplog)
    assert len(warnings) == 1
    assert warnings[0].endswith("RadiationType, TreatmentMachineName, SourceAxisDistance.")


def test_build_beam_writes_stated_optional_values_without_a_warning(caplog):
    beam = _beam_with_asymx()
    beam.update(RadiationType="ELECTRON", TreatmentMachineName="Linac 3", SourceAxisDistance=800.0)

    with caplog.at_level(logging.WARNING, logger=_PYCONVERT_WRITER_LOGGER):
        beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert beam_ds.RadiationType == "ELECTRON"
    assert beam_ds.TreatmentMachineName == "Linac 3"
    assert float(beam_ds.SourceAxisDistance) == 800.0
    assert _empty_warnings(caplog) == []


def test_build_beam_treats_the_old_placeholder_machine_name_as_not_stated():
    """Older plan.json files hold the placeholder text "Unknown": written empty."""
    beam = _beam_with_asymx()
    beam["TreatmentMachineName"] = "Unknown"

    beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert beam_ds["TreatmentMachineName"].VM == 0


def test_plan_with_its_source_dicom_does_not_gain_values_the_source_lacks(dicom_filepath, tmp_path):
    """Source without machine name and SAD: written empty, not "Unknown" and 1000."""
    source = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])
    source.BeamSequence[0].TreatmentMachineName = ""
    del source.BeamSequence[0].SourceAxisDistance
    plan = Plan()
    plan._load_dicom_file(source)
    plan.preprocess(interpolate=False)

    beam = _write(plan, dicom_filepath, tmp_path).BeamSequence[0]

    assert beam["TreatmentMachineName"].VM == 0
    assert beam["SourceAxisDistance"].VM == 0
    assert beam.RadiationType == "PHOTON"  # stated by the source, kept


@pytest.mark.parametrize(("stored", "written"), [(20.0, 20), (1, 1), (0, 0)])
def test_create_dicom_plan_writes_the_stated_number_of_fractions(
    dicom_filepath, tmp_path, stored, written
):
    plan = _json_only_plan(dicom_filepath, lambda info: info.update(Fractions=stored))

    group = _write(plan, dicom_filepath, tmp_path).FractionGroupSequence[0]

    assert int(group.NumberOfFractionsPlanned) == written


@pytest.mark.parametrize("state", ["absent", "none"])
def test_create_dicom_plan_writes_unstated_fractions_empty_and_warns(
    dicom_filepath, tmp_path, state, caplog
):
    def edit(info: dict) -> None:
        if state == "absent":
            del info["Fractions"]
        else:
            info["Fractions"] = None

    plan = _json_only_plan(dicom_filepath, edit)

    with caplog.at_level(logging.WARNING, logger=_PYCONVERT_WRITER_LOGGER):
        group = _write(plan, dicom_filepath, tmp_path).FractionGroupSequence[0]

    assert "NumberOfFractionsPlanned" in group
    assert group["NumberOfFractionsPlanned"].VM == 0  # not 1
    messages = [r.getMessage() for r in caplog.records if r.name == _PYCONVERT_WRITER_LOGGER]
    assert sum("states no number of fractions" in m for m in messages) == 1


@pytest.mark.parametrize("stored", [20.5, -1, float("nan")])
def test_create_dicom_plan_refuses_fractions_that_are_not_a_whole_number(
    dicom_filepath, tmp_path, stored
):
    plan = _json_only_plan(dicom_filepath, lambda info: info.update(Fractions=stored))

    with pytest.raises(ValueError, match="Fractions must be a whole, non-negative number"):
        _write(plan, dicom_filepath, tmp_path)
    assert not (tmp_path / "generated_rtplan.dcm").exists()


@pytest.mark.parametrize(
    ("meterset", "message"),
    [
        (..., "BeamMeterset is not stated in the plan data"),
        (None, "BeamMeterset is not stated in the plan data"),
        (-5.0, "BeamMeterset must not be negative"),
        (float("nan"), "BeamMeterset is not a finite number"),
    ],
)
def test_create_dicom_plan_refuses_a_beam_without_a_usable_meterset(
    dicom_filepath, tmp_path, meterset, message
):
    """``...`` = key absent. No RTPLAN with 0 MU is written."""

    def edit(info: dict) -> None:
        if meterset is ...:
            del info["BeamSequence"][0]["BeamMeterset"]
        else:
            info["BeamSequence"][0]["BeamMeterset"] = meterset

    plan = _json_only_plan(dicom_filepath, edit)

    with pytest.raises(ValueError, match=message):
        _write(plan, dicom_filepath, tmp_path)
    assert not (tmp_path / "generated_rtplan.dcm").exists()


# --- Beam name and dosimeter unit: as stated, or left out - never generated ----------------


def _unit_warnings(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == _PYCONVERT_WRITER_LOGGER and "PrimaryDosimeterUnit" in r.getMessage()
    ]


@pytest.mark.parametrize(
    ("name", "unit"), [("A1", "MU"), ("Arc CW 181-179", "MINUTE"), ("Unknown", "MU")]
)
def test_build_beam_writes_the_stated_name_and_dosimeter_unit(name, unit, caplog):
    """A beam really named "Unknown" keeps its name (no placeholder exists for this key)."""
    beam = _beam_with_asymx()
    beam.update(BeamName=name, PrimaryDosimeterUnit=unit)

    with caplog.at_level(logging.WARNING, logger=_PYCONVERT_WRITER_LOGGER):
        beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert beam_ds.BeamName == name
    assert beam_ds.PrimaryDosimeterUnit == unit
    assert _unit_warnings(caplog) == []


@pytest.mark.parametrize("not_stated", [..., None, ""])
def test_build_beam_leaves_an_unstated_name_and_dosimeter_unit_out(not_stated, caplog):
    """``...`` = key absent. Neither "Beam_1" nor "MU" is put in; the unit gets a warning."""
    beam = _beam_with_asymx()
    for key in ("BeamName", "PrimaryDosimeterUnit"):
        if not_stated is ...:
            beam.pop(key, None)
        else:
            beam[key] = not_stated

    with caplog.at_level(logging.WARNING, logger=_PYCONVERT_WRITER_LOGGER):
        beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert "BeamName" not in beam_ds
    assert "PrimaryDosimeterUnit" not in beam_ds
    warnings = _unit_warnings(caplog)
    assert len(warnings) == 1
    assert "does not state the unit of the beam meterset" in warnings[0]


def test_plan_written_from_plan_json_alone_keeps_the_beam_name_and_dosimeter_unit(
    dicom_filepath, tmp_path
):
    """Phantom beam "1" in MU: the same after DICOM -> plan.json -> DICOM (not "Beam_1")."""
    source = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])

    beam = _write(_json_only_plan(dicom_filepath), dicom_filepath, tmp_path).BeamSequence[0]

    assert beam.BeamName == source.BeamSequence[0].BeamName == "1"
    assert beam.PrimaryDosimeterUnit == source.BeamSequence[0].PrimaryDosimeterUnit == "MU"


def test_plan_json_from_before_name_and_unit_were_stored_is_written_without_them(
    dicom_filepath, tmp_path
):
    def edit(info: dict) -> None:
        del info["BeamSequence"][0]["BeamName"]
        del info["BeamSequence"][0]["PrimaryDosimeterUnit"]

    beam = _write(_json_only_plan(dicom_filepath, edit), dicom_filepath, tmp_path).BeamSequence[0]

    assert "BeamName" not in beam
    assert "PrimaryDosimeterUnit" not in beam


def test_plan_with_its_source_dicom_does_not_gain_a_name_or_unit_the_source_lacks(
    dicom_filepath, tmp_path
):
    source = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])
    del source.BeamSequence[0].BeamName
    del source.BeamSequence[0].PrimaryDosimeterUnit
    plan = Plan()
    plan._load_dicom_file(source)
    plan.preprocess(interpolate=False)

    beam = _write(plan, dicom_filepath, tmp_path).BeamSequence[0]

    assert "BeamName" not in beam
    assert "PrimaryDosimeterUnit" not in beam


# --- Prescriptions: the stored target dose references are written back ----------------------


def _prescription(number=1, roi=3, structure_type="VOLUME", dose=60.0) -> dict:
    return {
        "dose_reference_number": number,
        "referenced_roi_number": roi,
        "structure_type": structure_type,
        "dose": dose,
    }


def _plan_with_prescriptions(dicom_filepath, prescriptions) -> Plan:
    """The phantom plan from its JSON alone, holding the given list (``...`` = key removed)."""

    def edit(info: dict) -> None:
        if prescriptions is ...:
            del info["Prescriptions"]
        else:
            info["Prescriptions"] = prescriptions

    return _json_only_plan(dicom_filepath, edit)


def _reread_prescriptions(written: pydicom.Dataset) -> list[dict]:
    reread = Plan()
    reread._load_dicom_file(written)
    return reread.preprocess(interpolate=False)["Prescriptions"]


def _prescription_warnings(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == _PYCONVERT_WRITER_LOGGER and r.getMessage().startswith("Dose reference")
    ]


def test_plan_written_from_plan_json_alone_keeps_its_prescription(dicom_filepath, tmp_path, caplog):
    """Phantom: 60 Gy to ROI 3 (PTV), dose reference 1, written from plan.json alone."""
    with caplog.at_level(logging.WARNING, logger=_PYCONVERT_WRITER_LOGGER):
        written = _write(_json_only_plan(dicom_filepath), dicom_filepath, tmp_path)

    assert len(written.DoseReferenceSequence) == 1
    item = written.DoseReferenceSequence[0]
    assert int(item.DoseReferenceNumber) == 1
    assert item.DoseReferenceType == "TARGET"
    assert item.DoseReferenceStructureType == "VOLUME"
    assert int(item.ReferencedROINumber) == 3
    assert float(item.TargetPrescriptionDose) == 60.0
    assert "DoseReferenceUID" not in item  # optional, and not stated by the plan data
    assert _reread_prescriptions(written) == [_prescription()]
    assert _prescription_warnings(caplog) == []


def test_create_dicom_plan_writes_every_stored_prescription_in_order(dicom_filepath, tmp_path):
    """A boost: 60 Gy to ROI 3 and 66 Gy to ROI 4, numbered 1 and 5."""
    stored = [_prescription(), _prescription(number=5, roi=4, dose=66.0)]

    written = _write(_plan_with_prescriptions(dicom_filepath, stored), dicom_filepath, tmp_path)

    assert [int(i.DoseReferenceNumber) for i in written.DoseReferenceSequence] == [1, 5]
    assert _reread_prescriptions(written) == stored


def test_create_dicom_plan_leaves_a_prescribed_dose_out_when_none_is_stated(
    dicom_filepath, tmp_path
):
    stored = [_prescription(dose=None)]

    written = _write(_plan_with_prescriptions(dicom_filepath, stored), dicom_filepath, tmp_path)

    item = written.DoseReferenceSequence[0]
    assert "TargetPrescriptionDose" not in item
    assert int(item.ReferencedROINumber) == 3
    assert _reread_prescriptions(written) == stored


@pytest.mark.parametrize("stored", [..., None, []])
def test_create_dicom_plan_writes_no_dose_references_for_a_plan_without_prescription(
    dicom_filepath, tmp_path, stored
):
    """``...`` = key absent."""
    written = _write(_plan_with_prescriptions(dicom_filepath, stored), dicom_filepath, tmp_path)

    assert "DoseReferenceSequence" not in written


def _rtstruct_without_roi(dicom_filepath, roi_number: int) -> pydicom.dataset.FileDataset:
    rtstruct = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RS*.dcm"))[0])
    rtstruct.StructureSetROISequence = [
        roi for roi in rtstruct.StructureSetROISequence if int(roi.ROINumber) != roi_number
    ]
    return rtstruct


def test_prescription_to_an_roi_that_is_not_written_keeps_its_dose_as_a_site_reference(
    dicom_filepath, tmp_path, caplog
):
    """The target is missing from the written structure set (e.g. not in the ROI map)."""
    plan = _json_only_plan(dicom_filepath)

    with caplog.at_level(logging.WARNING, logger=_PYCONVERT_WRITER_LOGGER):
        create_dicom_plan(
            plan=plan, output_dir=tmp_path, structure_set=_rtstruct_without_roi(dicom_filepath, 3)
        )

    item = pydicom.dcmread(tmp_path / "generated_rtplan.dcm").DoseReferenceSequence[0]
    assert item.DoseReferenceStructureType == "SITE"
    assert "ReferencedROINumber" not in item
    assert float(item.TargetPrescriptionDose) == 60.0
    warnings = _prescription_warnings(caplog)
    assert len(warnings) == 2
    assert "ROI number 3 is not in the structure set written alongside" in warnings[0]
    assert "stated as VOLUME but without a usable ROI; written as SITE" in warnings[1]


@pytest.mark.parametrize(
    ("structure_type", "roi", "written_type", "written_roi", "warned"),
    [
        ("VOLUME", None, "SITE", None, True),
        ("POINT", None, "SITE", None, True),
        ("POINT", 3, "POINT", 3, False),
        ("COORDINATES", None, "SITE", None, True),
        ("SITE", None, "SITE", None, False),
        ("SITE", 3, "SITE", 3, False),
        ("SITE", 99, "SITE", None, True),
    ],
)
def test_prescription_that_cannot_be_valid_as_stated_is_written_as_a_site_reference(
    dicom_filepath, tmp_path, caplog, structure_type, roi, written_type, written_roi, warned
):
    stored = [_prescription(roi=roi, structure_type=structure_type)]
    plan = _plan_with_prescriptions(dicom_filepath, stored)

    with caplog.at_level(logging.WARNING, logger=_PYCONVERT_WRITER_LOGGER):
        item = _write(plan, dicom_filepath, tmp_path).DoseReferenceSequence[0]

    assert item.DoseReferenceStructureType == written_type
    assert (int(item.ReferencedROINumber) if "ReferencedROINumber" in item else None) == written_roi
    assert float(item.TargetPrescriptionDose) == 60.0  # the dose is kept in every case
    assert bool(_prescription_warnings(caplog)) is warned


@pytest.mark.parametrize(
    ("stored", "message"),
    [
        ([_prescription(number=None)], "dose_reference_number is not stated"),
        ([_prescription(), _prescription(roi=4)], "dose_reference_number 1 occurs twice"),
        ([_prescription(structure_type=None)], "structure_type is not stated"),
        ([_prescription(structure_type=" ")], "structure_type is not stated"),
        ([_prescription(dose=-60.0)], "must be a finite, non-negative number"),
        ([_prescription(dose=float("nan"))], "must be a finite, non-negative number"),
    ],
)
def test_create_dicom_plan_refuses_prescriptions_that_cannot_be_right(
    dicom_filepath, tmp_path, stored, message
):
    plan = _plan_with_prescriptions(dicom_filepath, stored)

    with pytest.raises(ValueError, match=message):
        _write(plan, dicom_filepath, tmp_path)
    assert not (tmp_path / "generated_rtplan.dcm").exists()


def _source_plan_with_an_organ_at_risk_reference(dicom_filepath) -> pydicom.Dataset:
    source = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])
    organ = pydicom.Dataset()
    organ.DoseReferenceNumber = 2
    organ.DoseReferenceStructureType = "VOLUME"
    organ.DoseReferenceType = "ORGAN_AT_RISK"
    organ.ReferencedROINumber = 5
    organ.OrganAtRiskMaximumDose = 50.0
    source.DoseReferenceSequence = [*source.DoseReferenceSequence, organ]
    return source


def test_plan_with_its_source_dicom_keeps_the_source_dose_references_unchanged(
    dicom_filepath, tmp_path, caplog
):
    """Target and organ-at-risk entries, with everything the plan data does not hold."""
    source = _source_plan_with_an_organ_at_risk_reference(dicom_filepath)
    plan = Plan()
    plan._load_dicom_file(source)
    plan.preprocess(interpolate=False)

    with caplog.at_level(logging.WARNING, logger=_PYCONVERT_WRITER_LOGGER):
        written = _write(plan, dicom_filepath, tmp_path)

    assert list(written.DoseReferenceSequence) == list(source.DoseReferenceSequence)
    assert written.DoseReferenceSequence[0].DoseReferenceUID  # the source's own, kept
    assert written.DoseReferenceSequence[1].DoseReferenceType == "ORGAN_AT_RISK"
    assert _prescription_warnings(caplog) == []


def test_plan_with_its_source_dicom_warns_when_a_dose_reference_names_an_unwritten_roi(
    dicom_filepath, tmp_path, caplog
):
    source = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])
    plan = Plan()
    plan._load_dicom_file(source)
    plan.preprocess(interpolate=False)

    with caplog.at_level(logging.WARNING, logger=_PYCONVERT_WRITER_LOGGER):
        create_dicom_plan(
            plan=plan, output_dir=tmp_path, structure_set=_rtstruct_without_roi(dicom_filepath, 3)
        )

    item = pydicom.dcmread(tmp_path / "generated_rtplan.dcm").DoseReferenceSequence[0]
    assert item == source.DoseReferenceSequence[0]  # kept as the source states it
    warnings = _prescription_warnings(caplog)
    assert len(warnings) == 1
    assert "names ROI number 3, which is not in the structure set" in warnings[0]


# --- Wedges, compensators, bolus, blocks: written back without them, consistently -----------

_ACCESSORY_TAGS = {
    "wedge": ("NumberOfWedges", "WedgeSequence"),
    "compensator": ("NumberOfCompensators", "CompensatorSequence"),
    "bolus": ("NumberOfBoli", "ReferencedBolusSequence"),
    "block": ("NumberOfBlocks", "BlockSequence"),
}


def _with_accessory(dataset, accessory: str):
    """Add one wedge / compensator / bolus / block to the first (treatment) beam, in place."""
    beam = dataset.BeamSequence[0]
    item = pydicom.Dataset()
    if accessory == "wedge":
        item.WedgeNumber = 1
        item.WedgeType = "STANDARD"
        item.WedgeAngle = 30
        item.WedgeFactor = 0.7
        item.WedgeOrientation = 0.0
        beam.NumberOfWedges = 1
        beam.WedgeSequence = [item]
        position = pydicom.Dataset()
        position.ReferencedWedgeNumber = 1
        position.WedgePosition = "IN"
        beam.ControlPointSequence[0].WedgePositionSequence = [position]
    elif accessory == "compensator":
        item.CompensatorNumber = 1
        item.MaterialID = "BRASS"
        item.CompensatorRows = 1
        item.CompensatorColumns = 2
        item.CompensatorPixelSpacing = [5.0, 5.0]
        item.CompensatorPosition = [-5.0, 2.5]
        item.CompensatorThicknessData = [1.0, 2.0]
        beam.NumberOfCompensators = 1
        beam.CompensatorSequence = [item]
    elif accessory == "bolus":
        item.ReferencedROINumber = 2
        beam.NumberOfBoli = 1
        beam.ReferencedBolusSequence = [item]
    else:
        item.BlockNumber = 1
        item.BlockType = "SHIELDING"
        item.BlockDivergence = "PRESENT"
        item.MaterialID = "CERROBEND"
        item.BlockThickness = 70.0
        item.BlockNumberOfPoints = 3
        item.BlockData = [0.0, 0.0, 10.0, 0.0, 0.0, 10.0]
        beam.NumberOfBlocks = 1
        beam.BlockSequence = [item]
    return dataset


def _accessory_write_warnings(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == _PYCONVERT_WRITER_LOGGER and "written WITHOUT them" in r.getMessage()
    ]


@pytest.mark.parametrize("accessory", ["wedge", "compensator", "bolus", "block"])
def test_plan_with_its_source_dicom_is_written_without_the_accessory_and_its_list(
    dicom_filepath, tmp_path, accessory, caplog
):
    """The count is written as 0 and the copied list is removed with it."""
    source = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])
    plan = Plan()
    plan._load_dicom_file(_with_accessory(source, accessory))
    plan.preprocess(interpolate=False)

    with caplog.at_level(logging.WARNING, logger=_PYCONVERT_WRITER_LOGGER):
        beam = _write(plan, dicom_filepath, tmp_path).BeamSequence[0]

    for count_keyword, sequence_keyword in _ACCESSORY_TAGS.values():
        assert int(getattr(beam, count_keyword)) == 0
        assert sequence_keyword not in beam
    assert all("WedgePositionSequence" not in cp for cp in beam.ControlPointSequence)
    warnings = _accessory_write_warnings(caplog)
    assert len(warnings) == 1
    assert f"Beam 1: the source beam carries {accessory};" in warnings[0]
    # Everything else is still the phantom beam.
    assert int(beam.NumberOfControlPoints) == 76
    assert float(beam.FinalCumulativeMetersetWeight) == 1.0


def test_plan_without_accessories_is_written_with_zero_counts_and_no_warning(
    dicom_filepath, tmp_path, caplog
):
    source = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])
    plan = Plan()
    plan._load_dicom_file(source)
    plan.preprocess(interpolate=False)

    with caplog.at_level(logging.WARNING, logger=_PYCONVERT_WRITER_LOGGER):
        beam = _write(plan, dicom_filepath, tmp_path).BeamSequence[0]

    for count_keyword, sequence_keyword in _ACCESSORY_TAGS.values():
        assert int(getattr(beam, count_keyword)) == 0
        assert sequence_keyword not in beam
    assert _accessory_write_warnings(caplog) == []


def test_plan_written_from_plan_json_alone_states_zero_accessories(dicom_filepath, tmp_path):
    beam = _write(_json_only_plan(dicom_filepath), dicom_filepath, tmp_path).BeamSequence[0]

    for count_keyword, sequence_keyword in _ACCESSORY_TAGS.values():
        assert int(getattr(beam, count_keyword)) == 0
        assert sequence_keyword not in beam


# --- Fluence mode (e.g. flattening-filter-free): written back as stated ---------------------


def _fluence(beam_ds) -> tuple[str | None, str | None] | None:
    """``(FluenceMode, FluenceModeID)`` of the written beam, or None without the sequence."""
    if "PrimaryFluenceModeSequence" not in beam_ds:
        return None
    (item,) = beam_ds.PrimaryFluenceModeSequence
    return str(item.FluenceMode), (str(item.FluenceModeID) if "FluenceModeID" in item else None)


def _fluence_warnings(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == _PYCONVERT_WRITER_LOGGER and "fluence mode" in r.getMessage()
    ]


@pytest.mark.parametrize(
    ("mode", "mode_id"),
    [("STANDARD", None), ("NON_STANDARD", "FFF"), ("NON_STANDARD", "SRS"), ("STANDARD", "X")],
)
def test_build_beam_writes_the_stated_fluence_mode(mode, mode_id, caplog):
    beam = _beam_with_asymx()
    beam.update(FluenceMode=mode, FluenceModeID=mode_id)

    with caplog.at_level(logging.WARNING, logger=_PYCONVERT_WRITER_LOGGER):
        beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert _fluence(beam_ds) == (mode, mode_id)
    assert _fluence_warnings(caplog) == []


@pytest.mark.parametrize("not_stated", [..., None, ""])
def test_build_beam_writes_no_fluence_mode_when_none_is_stated(not_stated):
    """``...`` = keys absent. The beam is not declared STANDARD by default."""
    beam = _beam_with_asymx()
    for key in ("FluenceMode", "FluenceModeID"):
        if not_stated is ...:
            beam.pop(key, None)
        else:
            beam[key] = not_stated

    beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert _fluence(beam_ds) is None


@pytest.mark.parametrize(
    ("mode", "mode_id", "message"),
    [
        ("FFF", None, "FluenceMode must be one of"),
        ("standard", None, "FluenceMode must be one of"),
        (None, "FFF", "FluenceModeID 'FFF' is stated without a FluenceMode"),
    ],
)
def test_build_beam_refuses_a_fluence_mode_that_cannot_be_right(mode, mode_id, message):
    beam = _beam_with_asymx()
    beam.update(FluenceMode=mode, FluenceModeID=mode_id)

    with pytest.raises(ValueError, match=message):
        _build_beam_dataset(beam, 0, None, 0)


def test_build_beam_writes_a_non_standard_mode_without_id_as_stated_and_warns(caplog):
    beam = _beam_with_asymx()
    beam.update(FluenceMode="NON_STANDARD", FluenceModeID=None)

    with caplog.at_level(logging.WARNING, logger=_PYCONVERT_WRITER_LOGGER):
        beam_ds, _leaf_pairs = _build_beam_dataset(beam, 0, None, 0)

    assert _fluence(beam_ds) == ("NON_STANDARD", None)
    assert len(_fluence_warnings(caplog)) == 1


def _source_with_fluence_mode(dicom_filepath, mode, mode_id=None) -> pydicom.Dataset:
    source = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])
    beam = source.BeamSequence[0]
    if mode is None:
        del beam.PrimaryFluenceModeSequence
        return source
    item = pydicom.Dataset()
    item.FluenceMode = mode
    if mode_id is not None:
        item.FluenceModeID = mode_id
    beam.PrimaryFluenceModeSequence = [item]
    return source


def _json_only_plan_of(source: pydicom.Dataset) -> Plan:
    plan = Plan()
    plan._load_dicom_file(source)
    reloaded = Plan.from_json(plan_dict=json.loads(json.dumps(plan.preprocess(interpolate=False))))
    assert reloaded.dcm_plan is None
    reloaded.preprocess(interpolate=False)
    return reloaded


@pytest.mark.parametrize(
    ("mode", "mode_id"), [("STANDARD", None), ("NON_STANDARD", "FFF"), (None, None)]
)
def test_plan_written_from_plan_json_alone_keeps_the_fluence_mode(
    dicom_filepath, tmp_path, mode, mode_id
):
    """Phantom (STANDARD), an FFF beam, and a beam whose plan states no mode at all."""
    plan = _json_only_plan_of(_source_with_fluence_mode(dicom_filepath, mode, mode_id))

    written = _write(plan, dicom_filepath, tmp_path)

    assert _fluence(written.BeamSequence[0]) == (None if mode is None else (mode, mode_id))
    reread = Plan()
    reread._load_dicom_file(written)
    beam = reread.preprocess(interpolate=False)["BeamSequence"][0]
    assert (beam["FluenceMode"], beam["FluenceModeID"]) == (mode, mode_id)


def test_plan_with_its_source_dicom_keeps_the_source_fluence_mode(dicom_filepath, tmp_path):
    plan = Plan()
    plan._load_dicom_file(_source_with_fluence_mode(dicom_filepath, "NON_STANDARD", "FFF"))
    plan.preprocess(interpolate=False)

    written = _write(plan, dicom_filepath, tmp_path)

    assert _fluence(written.BeamSequence[0]) == ("NON_STANDARD", "FFF")


# --- Study date: stamped like the rest of the case identity --------------------------------


def _write_with(plan: Plan, dicom_filepath, tmp_path, **kwargs) -> pydicom.Dataset:
    rtstruct = sorted(_phantom_case_dir(dicom_filepath).glob("RS*.dcm"))[0]
    create_dicom_plan(plan=plan, output_dir=tmp_path, structure_set=rtstruct, **kwargs)
    return pydicom.dcmread(tmp_path / "generated_rtplan.dcm")


def _plan_with_source_dicom(dicom_filepath) -> Plan:
    plan = Plan()
    plan._load_dicom_file(
        pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])
    )
    plan.preprocess(interpolate=False)
    return plan


@pytest.mark.parametrize("with_source_dicom", [True, False])
@pytest.mark.parametrize(("date", "time"), [("20190312", "101500"), ("", "")])
def test_create_dicom_plan_stamps_the_study_date_it_is_given(
    dicom_filepath, tmp_path, with_source_dicom, date, time
):
    """Also on a plan deep-copied from its source, which otherwise keeps the source's date."""
    plan = (
        _plan_with_source_dicom(dicom_filepath)
        if with_source_dicom
        else _json_only_plan(dicom_filepath)
    )

    written = _write_with(plan, dicom_filepath, tmp_path, study_date=date, study_time=time)

    assert "StudyDate" in written and written.StudyDate == date
    assert "StudyTime" in written and written.StudyTime == time


def test_create_dicom_plan_keeps_the_copied_study_date_when_none_is_given(dicom_filepath, tmp_path):
    source = pydicom.dcmread(sorted(_phantom_case_dir(dicom_filepath).glob("RP*.dcm"))[0])

    written = _write_with(_plan_with_source_dicom(dicom_filepath), dicom_filepath, tmp_path)

    assert written.StudyDate == source.StudyDate
    assert written.StudyTime == source.StudyTime
