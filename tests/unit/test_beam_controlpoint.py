import logging
from types import SimpleNamespace

import numpy as np
import pytest

from pyconvert.handlers.plan import control_point as control_point_module
from pyconvert.handlers.plan.beam import Beam, _neutralize_inactive_aperture
from pyconvert.handlers.plan.control_point import (
    ControlPoint,
    interpolate_control_point,
    leaf_row_edges,
)
from pyconvert.handlers.plan.interpolation import InterpolationSpec


def _device_pos(kind, values):
    return SimpleNamespace(RTBeamLimitingDeviceType=kind, LeafJawPositions=values)


def _cp_dataset(index, cmw, angle, isocenter, rotation, mlcx_vals, asymy_vals=None, ssd=1000.0):
    seq = [_device_pos("MLCX", mlcx_vals)]
    if asymy_vals is not None:
        seq.append(_device_pos("ASYMY", asymy_vals))

    cp = SimpleNamespace(
        ControlPointIndex=index,
        CumulativeMetersetWeight=cmw,
        BeamLimitingDevicePositionSequence=seq,
        IsocenterPosition=isocenter,
        GantryRotationDirection=rotation,
        BeamLimitingDeviceAngle=0.0,
        NominalBeamEnergy=6.0,
        SourceToSurfaceDistance=ssd,
    )
    if angle is not None:
        cp.GantryAngle = angle
    return cp


def _beam_file(control_points):
    return SimpleNamespace(
        BeamNumber=1,
        ControlPointSequence=control_points,
        NumberOfControlPoints=len(control_points),
        BeamType="DYNAMIC",
        RadiationType="PHOTON",
        SourceAxisDistance=1000.0,
        BeamLimitingDeviceSequence=[
            SimpleNamespace(RTBeamLimitingDeviceType="ASYMY", NumberOfLeafJawPairs=1),
            SimpleNamespace(RTBeamLimitingDeviceType="MLCX", NumberOfLeafJawPairs=2),
        ],
    )


def _vmat_beam(angles, rotation="CW", meterset=100.0):
    """Build a VMAT Beam over the given native gantry angles (linear cmw 0->1)."""
    cmws = np.linspace(0.0, 1.0, len(angles))
    cps = [
        _cp_dataset(
            i,
            float(cmws[i]),
            float(angles[i]),
            [1.0, 2.0, 3.0],
            rotation,
            [-10.0, -5.0, 5.0, 10.0],
            [-20.0, 20.0],
        )
        for i in range(len(angles))
    ]
    return Beam.from_dicom(BeamFile=_beam_file(cps), Meterset=meterset)


def test_beam_init_imrt_propagates_single_gantry_angle():
    cp0 = _cp_dataset(
        index=0,
        cmw=0.0,
        angle=15.0,
        isocenter=[0.0, 0.0, 0.0],
        rotation="NONE",
        mlcx_vals=[-10.0, -5.0, 5.0, 10.0],
        asymy_vals=[-20.0, 20.0],
    )
    # Missing GantryAngle and ASYMY in CP1 should be filled from previous CP.
    cp1 = _cp_dataset(
        index=1,
        cmw=1.0,
        angle=None,
        isocenter=[0.0, 0.0, 0.0],
        rotation="NONE",
        mlcx_vals=[-9.0, -4.0, 4.0, 9.0],
        asymy_vals=None,
    )

    beam = Beam.from_dicom(BeamFile=_beam_file([cp0, cp1]), Meterset=200.0)

    assert beam.plan_type == "IMRT"
    assert [cp.gantry_angle for cp in beam.control_points] == [15.0, 15.0]
    assert beam.control_points[1].get_asym_y() is not None
    assert beam.beam_info["BeamMeterset"] == 200.0
    assert beam.beam_info["LeafPairs"] == 2


def test_beam_interpolate_cw_native_full_coverage_no_offset():
    """A non-wrapping CW arc interpolates in the native gantry convention.

    The endpoints equal the raw first/last gantry angles, the grid covers the arc extent,
    and every control point is active.
    """
    cps = [
        _cp_dataset(0, 0.0, 10.0, [1.0, 2.0, 3.0], "CW", [-10.0, -5.0, 5.0, 10.0], [-20.0, 20.0]),
        _cp_dataset(1, 0.5, 12.0, [1.0, 2.0, 3.0], "CW", [-9.0, -4.0, 4.0, 9.0], [-20.0, 20.0]),
        _cp_dataset(2, 1.0, 14.0, [1.0, 2.0, 3.0], "CW", [-8.0, -3.0, 3.0, 8.0], [-20.0, 20.0]),
    ]

    beam = Beam.from_dicom(BeamFile=_beam_file(cps), Meterset=100.0)
    out = beam.interpolate(InterpolationSpec(num_points=5))

    angles = [cp.gantry_angle for cp in out]
    assert len(out) == 5
    # Native endpoints, without a +180 offset.
    assert angles[0] == pytest.approx(10.0)
    assert angles[-1] == pytest.approx(14.0)
    # Equidistant over the true extent, strictly increasing, all active.
    assert angles == pytest.approx([10.0, 11.0, 12.0, 13.0, 14.0])
    assert all(cp.is_active for cp in out)
    cmw = [cp.cumulative_meterset_weight for cp in out]
    assert cmw == sorted(cmw)


def test_controlpoint_fills_missing_device_positions_from_previous():
    cp0_ds = _cp_dataset(
        index=0,
        cmw=0.0,
        angle=10.0,
        isocenter=[0.0, 0.0, 0.0],
        rotation="CW",
        mlcx_vals=[-10.0, -5.0, 5.0, 10.0],
        asymy_vals=[-20.0, 20.0],
    )
    cp1_ds = _cp_dataset(
        index=1,
        cmw=0.2,
        angle=12.0,
        isocenter=[0.0, 0.0, 0.0],
        rotation="CW",
        mlcx_vals=[-9.0, -4.0, 4.0, 9.0],
        asymy_vals=None,
    )

    cp0 = ControlPoint.from_dicom(cp0_ds, cp0_ds)
    cp1 = ControlPoint.from_dicom(cp1_ds, cp0)

    assert cp1.get_asym_y() is not None
    assert np.array_equal(cp1.get_asym_y(), cp0.get_asym_y())


class _DummyCP:
    def __init__(self, angle, cmw, position_data, ssd=1000.0):
        self.gantry_angle = angle
        self.cumulative_meterset_weight = cmw
        self.source_to_surface_distance = ssd
        self.position_data = position_data

    def get_pos_data(self, key):
        return self.position_data[key]


def test_cpinterpolator_handles_zero_length_segment():
    """A zero-length segment (angle_before == angle_after) copies the boundary CP
    and stores the native gantry angle (mod 360)."""
    pos = {
        "MLCX": np.array([[-10.0, 10.0]], dtype=np.float64),
        "ASYMY": np.array([-20.0, 20.0], dtype=np.float64),
    }
    cp1 = _DummyCP(angle=180.0, cmw=0.25, position_data=pos)
    cp2 = _DummyCP(angle=180.0, cmw=0.75, position_data=pos)

    interp = interpolate_control_point(
        angle_out=180.0, cp1=cp1, cp2=cp2, angle_before=180.0, angle_after=180.0
    )

    assert interp.gantry_angle == pytest.approx(180.0)
    assert interp.cumulative_meterset_weight == 0.25
    assert np.array_equal(interp.position_data["MLCX"], pos["MLCX"])
    assert np.array_equal(interp.position_data["ASYMY"], pos["ASYMY"])


def test_beam_from_json_reconstructs_control_points():
    beam_data = {
        "NumberOfControlPoints": 2,
        "LeafPairs": 1,
        "BeamType": "DYNAMIC",
        "BeamMeterset": 200.0,
        "Isocenter": [0.0, 0.0, 0.0],
        "NominalBeamEnergy": "6MV",
        "RadiationType": "PHOTON",
        "SourceAxisDistance": 1000.0,
        "GantryRotationDirection": "CW",
        "BeamLimitingDeviceAngle": 0.0,
        "PlanType": "VMAT",
        "PatientPosition": "HFS",
        "GantryAngles": [0.0, 2.0],
        "CumulativeMetersetWeights": [0.0, 1.0],
        "SourceToSurfaceDistances": [900.0, 900.0],
        "MLCX": [[[-10.0, 10.0]], [[-9.0, 9.0]]],
        "ASYMY": [[-20.0, 20.0], [-20.0, 20.0]],
        "IsActive": [True, True],
    }

    beam = Beam.from_json(beam_data, beam_index=3)

    assert beam.beam_number == 3
    assert len(beam.control_points) == 2
    assert np.array_equal(beam.control_points[0].position_data["MLCX"], np.array([[-10.0, 10.0]]))
    assert beam.control_points[1].is_active is True


def test_beam_from_json_reconstructs_full_bld_set():
    """from_json rebuilds every present beam-limiting device, including ASYMX, into
    position_data and skips a device serialized as None."""
    beam_data = {
        "NumberOfControlPoints": 2,
        "LeafPairs": 1,
        "BeamType": "DYNAMIC",
        "BeamMeterset": 200.0,
        "Isocenter": [0.0, 0.0, 0.0],
        "NominalBeamEnergy": "6MV",
        "RadiationType": "PHOTON",
        "SourceAxisDistance": 1000.0,
        "GantryRotationDirection": "CW",
        "BeamLimitingDeviceAngle": 0.0,
        "PlanType": "VMAT",
        "PatientPosition": "HFS",
        "GantryAngles": [0.0, 2.0],
        "CumulativeMetersetWeights": [0.0, 1.0],
        "SourceToSurfaceDistances": [900.0, 900.0],
        # A Varian-style beam: MLCX + ASYMX + ASYMY present; MLCY/X/Y absent (None).
        "MLCX": [[[-10.0, 10.0]], [[-9.0, 9.0]]],
        "MLCY": None,
        "ASYMX": [[-200.0, 200.0], [-200.0, 200.0]],
        "ASYMY": [[-20.0, 20.0], [-20.0, 20.0]],
        "X": None,
        "Y": None,
        "IsActive": [True, True],
    }

    beam = Beam.from_json(beam_data, beam_index=5)

    assert len(beam.control_points) == 2
    for i in range(2):
        pd = beam.control_points[i].position_data
        # Present devices reconstructed with the right values/shape.
        assert np.array_equal(pd["ASYMX"], np.array([-200.0, 200.0]))
        assert np.array_equal(pd["ASYMY"], np.array([-20.0, 20.0]))
        assert pd["MLCX"].shape == (1, 2)
        # Absent (None) devices are simply not present as keys.
        assert "MLCY" not in pd
        assert "X" not in pd
        assert "Y" not in pd


def test_beam_from_json_raises_when_mlcx_absent():
    """A serialized beam with no MLCX is malformed and raises instead of loading
    with missing data."""
    beam_data = {
        "NumberOfControlPoints": 1,
        "GantryAngles": [0.0],
        "CumulativeMetersetWeights": [0.0],
        "SourceToSurfaceDistances": [900.0],
        "MLCX": None,
        "ASYMY": [[-20.0, 20.0]],
        "IsActive": [True],
    }

    with pytest.raises(ValueError, match="MLCX"):
        Beam.from_json(beam_data, beam_index=1)


def test_beam_from_arrays_marks_all_active():
    angles = np.array([0.0, 2.0])
    cmw = np.array([0.0, 1.0])
    ssd = np.array([900.0, 900.0])
    mlcx = np.array([[[-10.0, 10.0]], [[-9.0, 9.0]]])
    asymy = np.array([[[-20.0, 20.0]], [[-20.0, 20.0]]])

    beam = Beam.from_arrays(angles, cmw, 200.0, ssd, mlcx, asymy, np.array([0.0, 0.0, 0.0]))

    assert len(beam.control_points) == 2
    assert all(cp.is_active for cp in beam.control_points)


def test_beam_interpolate_cc_native_descending_no_offset():
    """A non-wrapping CC arc (descending native angles) interpolates natively:
    endpoints equal the raw first/last angles, the grid decreases across the true
    extent, and every control point is active.
    """
    cps = [
        _cp_dataset(0, 0.0, 14.0, [1.0, 2.0, 3.0], "CC", [-10.0, -5.0, 5.0, 10.0], [-20.0, 20.0]),
        _cp_dataset(1, 0.5, 12.0, [1.0, 2.0, 3.0], "CC", [-9.0, -4.0, 4.0, 9.0], [-20.0, 20.0]),
        _cp_dataset(2, 1.0, 10.0, [1.0, 2.0, 3.0], "CC", [-8.0, -3.0, 3.0, 8.0], [-20.0, 20.0]),
    ]

    beam = Beam.from_dicom(BeamFile=_beam_file(cps), Meterset=100.0)
    out = beam.interpolate(InterpolationSpec(num_points=5))

    angles = [cp.gantry_angle for cp in out]
    assert len(out) == 5
    assert angles == pytest.approx([14.0, 13.0, 12.0, 11.0, 10.0])
    assert all(cp.is_active for cp in out)
    cmw = [cp.cumulative_meterset_weight for cp in out]
    assert cmw == sorted(cmw)


def test_beam_interpolate_cw_zero_crossing_arc():
    """A CW arc that crosses gantry 0/360 interpolates without error and with
    monotone coverage: the unwrapped native angles stay strictly increasing (no
    misordered CP across the wrap) and the cumulative meterset weight is
    non-decreasing. Endpoints stay native (356 -> 4), all CPs active.
    """
    cps = [
        _cp_dataset(0, 0.0, 356.0, [1.0, 2.0, 3.0], "CW", [-10.0, -5.0, 5.0, 10.0], [-20.0, 20.0]),
        _cp_dataset(1, 0.25, 358.0, [1.0, 2.0, 3.0], "CW", [-9.0, -4.0, 4.0, 9.0], [-20.0, 20.0]),
        _cp_dataset(2, 0.5, 0.0, [1.0, 2.0, 3.0], "CW", [-8.0, -3.0, 3.0, 8.0], [-20.0, 20.0]),
        _cp_dataset(3, 0.75, 2.0, [1.0, 2.0, 3.0], "CW", [-7.0, -2.0, 2.0, 7.0], [-20.0, 20.0]),
        _cp_dataset(4, 1.0, 4.0, [1.0, 2.0, 3.0], "CW", [-6.0, -1.0, 1.0, 6.0], [-20.0, 20.0]),
    ]

    beam = Beam.from_dicom(BeamFile=_beam_file(cps), Meterset=100.0)
    out = beam.interpolate(InterpolationSpec(num_points=9))

    angles = [cp.gantry_angle for cp in out]
    assert len(out) == 9
    assert all(cp.is_active for cp in out)
    assert angles[0] == pytest.approx(356.0)
    assert angles[-1] == pytest.approx(4.0)
    # The arc crosses the wrap (values both just under 360 and just over 0).
    assert any(a > 355.0 for a in angles) and any(a < 5.0 for a in angles)
    # Unwrapping the output must recover a strictly increasing sequence: no CP is
    # dropped or reordered across the 0/360 discontinuity.
    unwrapped = np.unwrap(np.array(angles), period=360.0)
    assert np.all(np.diff(unwrapped) > 0)
    cmw = [cp.cumulative_meterset_weight for cp in out]
    assert cmw == sorted(cmw)


def test_beam_interpolate_cc_zero_crossing_arc():
    """A CC arc that crosses gantry 0/360 (descending through 0) interpolates
    with monotone coverage: unwrapped native angles stay strictly decreasing and
    the cumulative meterset weight is non-decreasing. Endpoints stay native.
    """
    cps = [
        _cp_dataset(0, 0.0, 4.0, [1.0, 2.0, 3.0], "CC", [-10.0, -5.0, 5.0, 10.0], [-20.0, 20.0]),
        _cp_dataset(1, 0.25, 2.0, [1.0, 2.0, 3.0], "CC", [-9.0, -4.0, 4.0, 9.0], [-20.0, 20.0]),
        _cp_dataset(2, 0.5, 0.0, [1.0, 2.0, 3.0], "CC", [-8.0, -3.0, 3.0, 8.0], [-20.0, 20.0]),
        _cp_dataset(3, 0.75, 358.0, [1.0, 2.0, 3.0], "CC", [-7.0, -2.0, 2.0, 7.0], [-20.0, 20.0]),
        _cp_dataset(4, 1.0, 356.0, [1.0, 2.0, 3.0], "CC", [-6.0, -1.0, 1.0, 6.0], [-20.0, 20.0]),
    ]

    beam = Beam.from_dicom(BeamFile=_beam_file(cps), Meterset=100.0)
    out = beam.interpolate(InterpolationSpec(num_points=9))

    angles = [cp.gantry_angle for cp in out]
    assert len(out) == 9
    assert all(cp.is_active for cp in out)
    assert angles[0] == pytest.approx(4.0)
    assert angles[-1] == pytest.approx(356.0)
    assert any(a > 355.0 for a in angles) and any(a < 5.0 for a in angles)
    unwrapped = np.unwrap(np.array(angles), period=360.0)
    assert np.all(np.diff(unwrapped) < 0)
    cmw = [cp.cumulative_meterset_weight for cp in out]
    assert cmw == sorted(cmw)


def test_interpolation_spec_rejects_nonpositive_num_points():
    """InterpolationSpec validates num_points > 0 (and rejects bool)."""
    for bad in (0, -1, -10):
        with pytest.raises(ValueError, match="positive integer"):
            InterpolationSpec(num_points=bad)
    with pytest.raises(ValueError, match="positive integer"):
        InterpolationSpec(num_points=True)  # bool is a subclass of int


def test_interpolation_spec_mutual_exclusion():
    """num_points and spacing_deg are mutually exclusive: exactly one must be set."""
    with pytest.raises(ValueError, match="exactly one"):
        InterpolationSpec(num_points=5, spacing_deg=2.0)
    with pytest.raises(ValueError, match="exactly one"):
        InterpolationSpec()  # neither set


def test_interpolation_spec_rejects_nonpositive_spacing():
    """InterpolationSpec validates spacing_deg > 0 (and rejects bool)."""
    for bad in (0.0, -1.0, -5.0):
        with pytest.raises(ValueError, match="positive number"):
            InterpolationSpec(spacing_deg=bad)
    with pytest.raises(ValueError, match="positive number"):
        InterpolationSpec(spacing_deg=True)  # bool is a subclass of int


def test_interpolation_spec_spacing_exact_divisor_uniform_grid():
    """An evenly-divisible window yields a uniform grid with both endpoints and no
    warning (anchor-from-start)."""
    grid = InterpolationSpec(spacing_deg=30.0).build_grid(210.0, 300.0)
    assert list(grid) == pytest.approx([210.0, 240.0, 270.0, 300.0])
    assert np.allclose(np.diff(grid), 30.0)  # uniform step


def test_interpolation_spec_spacing_non_divisor_short_last_step_warns(caplog):
    """A non-divisible window anchors at start, steps the exact spacing, then
    shortens the final interval to land on stop, and logs a warning."""
    with caplog.at_level(logging.WARNING, logger="pyconvert.handlers.plan.interpolation"):
        grid = InterpolationSpec(spacing_deg=40.0).build_grid(210.0, 300.0)
    # 40-deg steps from 210 (210, 250, 290), then a shortened 10-deg step onto 300.
    assert list(grid) == pytest.approx([210.0, 250.0, 290.0, 300.0])
    assert (grid[1] - grid[0]) == pytest.approx(40.0)
    assert (grid[-1] - grid[-2]) == pytest.approx(10.0)  # shortened final interval
    assert "not evenly divisible" in caplog.text


def test_interpolation_spec_spacing_cc_descending_non_divisor_warns(caplog):
    """A descending (CC) window steps downward and still shortens the final
    interval to land on stop, with a warning."""
    with caplog.at_level(logging.WARNING, logger="pyconvert.handlers.plan.interpolation"):
        grid = InterpolationSpec(spacing_deg=40.0).build_grid(300.0, 210.0)
    assert list(grid) == pytest.approx([300.0, 260.0, 220.0, 210.0])
    assert np.all(np.diff(grid) < 0)  # strictly descending
    assert (grid[-1] - grid[-2]) == pytest.approx(-10.0)
    assert "not evenly divisible" in caplog.text


def test_beam_interpolate_spacing_mode_cw_native():
    """spacing_deg drives Beam.interpolate over the true CW arc extent, natively."""
    cps = [
        _cp_dataset(0, 0.0, 10.0, [1.0, 2.0, 3.0], "CW", [-10.0, -5.0, 5.0, 10.0], [-20.0, 20.0]),
        _cp_dataset(1, 0.5, 12.0, [1.0, 2.0, 3.0], "CW", [-9.0, -4.0, 4.0, 9.0], [-20.0, 20.0]),
        _cp_dataset(2, 1.0, 14.0, [1.0, 2.0, 3.0], "CW", [-8.0, -3.0, 3.0, 8.0], [-20.0, 20.0]),
    ]
    beam = Beam.from_dicom(BeamFile=_beam_file(cps), Meterset=100.0)
    out = beam.interpolate(InterpolationSpec(spacing_deg=1.0))

    angles = [cp.gantry_angle for cp in out]
    assert angles == pytest.approx([10.0, 11.0, 12.0, 13.0, 14.0])
    assert all(cp.is_active for cp in out)


def test_beam_interpolate_spacing_mode_cc_native():
    """spacing_deg over a descending (CC) arc steps downward across the extent."""
    cps = [
        _cp_dataset(0, 0.0, 14.0, [1.0, 2.0, 3.0], "CC", [-10.0, -5.0, 5.0, 10.0], [-20.0, 20.0]),
        _cp_dataset(1, 0.5, 12.0, [1.0, 2.0, 3.0], "CC", [-9.0, -4.0, 4.0, 9.0], [-20.0, 20.0]),
        _cp_dataset(2, 1.0, 10.0, [1.0, 2.0, 3.0], "CC", [-8.0, -3.0, 3.0, 8.0], [-20.0, 20.0]),
    ]
    beam = Beam.from_dicom(BeamFile=_beam_file(cps), Meterset=100.0)
    out = beam.interpolate(InterpolationSpec(spacing_deg=1.0))

    angles = [cp.gantry_angle for cp in out]
    assert angles == pytest.approx([14.0, 13.0, 12.0, 11.0, 10.0])
    assert all(cp.is_active for cp in out)


def test_interpolation_spec_angles_validation():
    """The explicit angles mode validates non-empty + in-range, and is mutually
    exclusive with the other modes and with a pinned window."""
    with pytest.raises(ValueError, match="non-empty"):
        InterpolationSpec(angles=[])
    for bad in ([360.0], [-1.0], [10.0, 400.0]):
        with pytest.raises(ValueError, match=r"\[0, 360\)"):
            InterpolationSpec(angles=bad)
    # Mutually exclusive with num_points / spacing_deg.
    with pytest.raises(ValueError, match="exactly one"):
        InterpolationSpec(num_points=5, angles=[10.0])
    # A pinned window may not be combined with the angles mode.
    with pytest.raises(ValueError, match="not to the explicit angles"):
        InterpolationSpec(angles=[10.0], start_angle=0.0, stop_angle=20.0)


def test_interpolation_spec_pinned_window_validation():
    """start_angle/stop_angle must be set together and lie within [0, 360]."""
    with pytest.raises(ValueError, match="set together"):
        InterpolationSpec(num_points=5, start_angle=0.0)
    with pytest.raises(ValueError, match="set together"):
        InterpolationSpec(num_points=5, stop_angle=20.0)
    with pytest.raises(ValueError, match=r"\[0, 360\]"):
        InterpolationSpec(num_points=5, start_angle=-1.0, stop_angle=20.0)
    with pytest.raises(ValueError, match=r"\[0, 360\]"):
        InterpolationSpec(num_points=5, start_angle=0.0, stop_angle=400.0)


def test_beam_interpolate_angles_mode_keeps_original():
    """Passing the source native angles reproduces them exactly, all active
    ("keep original"), with the interpolated meterset weights preserved."""
    beam = _vmat_beam([10.0, 12.0, 14.0])
    out = beam.interpolate(InterpolationSpec(angles=[10.0, 12.0, 14.0]))

    assert [cp.gantry_angle for cp in out] == pytest.approx([10.0, 12.0, 14.0])
    assert all(cp.is_active for cp in out)
    assert [cp.cumulative_meterset_weight for cp in out] == pytest.approx([0.0, 0.5, 1.0])


def test_beam_interpolate_angles_mode_offarc_pads():
    """An explicit angle outside the real arc becomes inactive boundary-copied
    padding; an on-arc angle is interpolated active."""
    beam = _vmat_beam([10.0, 12.0, 14.0])  # cmw 0.0 .. 1.0
    out = beam.interpolate(InterpolationSpec(angles=[5.0, 11.0, 20.0]))

    before, mid, after = out
    # Before the arc start -> inactive copy of the first CP (cmw flat at 0.0).
    assert before.gantry_angle == pytest.approx(5.0)
    assert before.is_active is False
    assert before.cumulative_meterset_weight == pytest.approx(0.0)
    # On the arc -> active interpolated (11 is halfway between 10 and 12).
    assert mid.gantry_angle == pytest.approx(11.0)
    assert mid.is_active is True
    assert mid.cumulative_meterset_weight == pytest.approx(0.25)
    # After the arc stop -> inactive copy of the last CP (cmw flat at 1.0).
    assert after.gantry_angle == pytest.approx(20.0)
    assert after.is_active is False
    assert after.cumulative_meterset_weight == pytest.approx(1.0)


def test_beam_interpolate_pinned_window_pads_outside_arc():
    """A pinned absolute window interpolates active CPs on the real arc and emits
    inactive boundary-copied padding outside it (padding only under a pinned
    window)."""
    beam = _vmat_beam([10.0, 12.0, 14.0])  # arc extent [10, 14]
    out = beam.interpolate(InterpolationSpec(spacing_deg=1.0, start_angle=0.0, stop_angle=20.0))

    assert len(out) == 21  # 0..20 inclusive, step 1
    active = [cp for cp in out if cp.is_active]
    inactive = [cp for cp in out if not cp.is_active]
    # Active CPs cover exactly the real arc extent.
    assert sorted(cp.gantry_angle for cp in active) == pytest.approx([10.0, 11.0, 12.0, 13.0, 14.0])
    assert len(inactive) == 16
    # Padding before the arc copies the first CP; after the arc copies the last CP.
    pad_before = next(cp for cp in inactive if cp.gantry_angle < 10.0)
    pad_after = next(cp for cp in inactive if cp.gantry_angle > 14.0)
    assert pad_before.cumulative_meterset_weight == pytest.approx(0.0)
    assert pad_after.cumulative_meterset_weight == pytest.approx(1.0)


def test_beam_interpolate_pinned_full_arc_produces_padding():
    """A pinned full-arc window (start == stop) produces padding outside the real
    extent; every active CP's native angle lies within the arc."""
    beam = _vmat_beam([10.0, 12.0, 14.0])
    out = beam.interpolate(InterpolationSpec(spacing_deg=2.0, start_angle=0.0, stop_angle=0.0))

    active = [cp for cp in out if cp.is_active]
    inactive = [cp for cp in out if not cp.is_active]
    assert active and inactive  # both regions present
    assert all(10.0 <= cp.gantry_angle <= 14.0 for cp in active)


def test_beam_interpolate_multi_arc_count_vs_density_and_padding():
    """Two arcs of different extents: num_points gives equal counts, spacing_deg
    gives uniform density (per-arc counts vary), and a pinned window pads each arc
    outside its own real extent."""
    arc_a = _vmat_beam([10.0, 12.0, 14.0])  # extent 4 deg
    arc_b = _vmat_beam([100.0, 110.0, 120.0, 130.0])  # extent 30 deg

    # num_points -> equal counts across arcs, each over its own extent.
    out_a = arc_a.interpolate(InterpolationSpec(num_points=5))
    out_b = arc_b.interpolate(InterpolationSpec(num_points=5))
    assert len(out_a) == len(out_b) == 5
    assert out_a[0].gantry_angle == pytest.approx(10.0)
    assert out_a[-1].gantry_angle == pytest.approx(14.0)
    assert out_b[0].gantry_angle == pytest.approx(100.0)
    assert out_b[-1].gantry_angle == pytest.approx(130.0)

    # spacing_deg -> uniform density, so the longer arc gets more CPs.
    dens_a = arc_a.interpolate(InterpolationSpec(spacing_deg=2.0))
    dens_b = arc_b.interpolate(InterpolationSpec(spacing_deg=2.0))
    assert len(dens_a) == 3  # 4 deg / 2
    assert len(dens_b) == 16  # 30 deg / 2
    assert np.allclose(np.diff([cp.gantry_angle for cp in dens_a]), 2.0)

    # Pinned window -> equal counts across arcs and padding outside each real extent.
    spec = InterpolationSpec(spacing_deg=1.0, start_angle=0.0, stop_angle=140.0)
    pin_a = arc_a.interpolate(spec)
    pin_b = arc_b.interpolate(spec)
    assert len(pin_a) == len(pin_b) == 141  # same absolute window
    assert sorted(cp.gantry_angle for cp in pin_a if cp.is_active) == pytest.approx(
        [10.0, 11.0, 12.0, 13.0, 14.0]
    )
    assert min(cp.gantry_angle for cp in pin_b if cp.is_active) == pytest.approx(100.0)
    assert max(cp.gantry_angle for cp in pin_b if cp.is_active) == pytest.approx(130.0)
    assert any(not cp.is_active for cp in pin_a)
    assert any(not cp.is_active for cp in pin_b)


def test_beam_interpolate_neutralize_off_copies_boundary_aperture():
    """Default (neutralize off): inactive padding keeps the boundary CP aperture."""
    beam = _vmat_beam([10.0, 12.0, 14.0])
    spec = InterpolationSpec(
        spacing_deg=1.0, start_angle=0.0, stop_angle=20.0, neutralize_inactive_cps=False
    )
    out = beam.interpolate(spec)

    first = beam.control_points[0]
    last = beam.control_points[-1]
    pad_before = next(cp for cp in out if not cp.is_active and cp.gantry_angle < 10.0)
    pad_after = next(cp for cp in out if not cp.is_active and cp.gantry_angle > 14.0)
    # Padding aperture equals the copied boundary aperture (which is non-zero).
    assert np.array_equal(pad_before.position_data["MLCX"], first.position_data["MLCX"])
    assert np.array_equal(pad_after.position_data["MLCX"], last.position_data["MLCX"])
    assert pad_before.position_data["MLCX"].any()


def test_beam_interpolate_neutralize_on_blanks_only_inactive_aperture():
    """Neutralize on: inactive padding apertures become the closed-leaf sentinel
    (zeros), while cumulative MU and is_active are unchanged and active CPs keep a
    real aperture."""
    beam = _vmat_beam([10.0, 12.0, 14.0])
    spec = InterpolationSpec(
        spacing_deg=1.0, start_angle=0.0, stop_angle=20.0, neutralize_inactive_cps=True
    )
    out = beam.interpolate(spec)

    inactive = [cp for cp in out if not cp.is_active]
    active = [cp for cp in out if cp.is_active]
    assert inactive and active

    # Inactive apertures are neutralized to a closed (all-zero) aperture...
    for cp in inactive:
        assert not cp.position_data["MLCX"].any()
        assert not cp.position_data["ASYMY"].any()
    # ...but their boundary-flat cumulative MU and is_active flag are untouched.
    pad_before = next(cp for cp in inactive if cp.gantry_angle < 10.0)
    pad_after = next(cp for cp in inactive if cp.gantry_angle > 14.0)
    assert pad_before.cumulative_meterset_weight == pytest.approx(0.0)
    assert pad_after.cumulative_meterset_weight == pytest.approx(1.0)
    assert all(cp.is_active is False for cp in inactive)

    # Active (interpolated) CPs are not neutralized: they keep a real aperture.
    assert all(cp.position_data["MLCX"].any() for cp in active)


def test_neutralize_inactive_aperture_blanks_all_present_devices():
    """_neutralize_inactive_aperture zeros every present device, ASYMX included.

    A non-zero jaw on an inactive padding CP would read as a delivered jaw position. The
    meterset weight and is_active stay untouched.
    """
    cp = ControlPoint()
    cp.is_active = False
    cp.cumulative_meterset_weight = 0.5
    cp.position_data = {
        "MLCX": np.array([[-10.0, 10.0]], dtype=np.float64),
        "ASYMX": np.array([-50.0, 60.0], dtype=np.float64),
        "ASYMY": np.array([-20.0, 20.0], dtype=np.float64),
    }

    _neutralize_inactive_aperture(cp)

    # Every present device blanked to a closed (all-zero) sentinel; shapes preserved.
    for key in ("MLCX", "ASYMX", "ASYMY"):
        assert not cp.position_data[key].any(), f"{key} was not neutralized"
    assert cp.position_data["ASYMX"].shape == (2,)
    assert cp.position_data["MLCX"].shape == (1, 2)

    # Meterset / is_active untouched.
    assert cp.cumulative_meterset_weight == 0.5
    assert cp.is_active is False


def test_beam_interpolate_returns_empty_for_no_controlpoints():
    beam = Beam()
    beam.gantry_rotation_direction = "CW"
    beam.control_points = []

    assert beam.interpolate(InterpolationSpec(num_points=4)) == []


def test_beam_saveinfo_handles_missing_optional_fields():
    cp0 = SimpleNamespace(
        ControlPointIndex=0,
        CumulativeMetersetWeight=0.0,
        BeamLimitingDevicePositionSequence=[_device_pos("MLCX", [-10.0, -5.0, 5.0, 10.0])],
        IsocenterPosition=[0.0, 0.0, 0.0],
        GantryAngle=-180.0,
        GantryRotationDirection="CW",
        BeamLimitingDeviceAngle=0.0,
        SourceToSurfaceDistance=1000.0,
    )

    beam_file = SimpleNamespace(
        BeamNumber=1,
        ControlPointSequence=[cp0],
        NumberOfControlPoints=1,
        BeamType="DYNAMIC",
        RadiationType="PHOTON",
        BeamLimitingDeviceSequence=[
            SimpleNamespace(RTBeamLimitingDeviceType="MLCX", NumberOfLeafJawPairs=2),
        ],
    )

    beam = Beam.from_dicom(BeamFile=beam_file, Meterset=100.0)

    assert beam.beam_info["NominalBeamEnergy"] is None  # not stated: no placeholder text
    assert beam.beam_info["SourceAxisDistance"] is None


def test_beam_get_isocenter_raises_on_multiple_positions():
    cp0 = _cp_dataset(
        0, 0.0, -180.0, [0.0, 0.0, 0.0], "CW", [-10.0, -5.0, 5.0, 10.0], [-20.0, 20.0]
    )
    cp1 = _cp_dataset(1, 1.0, -176.0, [1.0, 0.0, 0.0], "CW", [-9.0, -4.0, 4.0, 9.0], [-20.0, 20.0])

    with pytest.raises(AttributeError, match="multiple isocenter"):
        Beam.from_dicom(BeamFile=_beam_file([cp0, cp1]), Meterset=100.0)


def test_controlpoint_getposdata_returns_none_for_missing_key():
    cp = ControlPoint()

    assert cp.get_pos_data("NOPE") is None


def test_controlpoint_getimage_dimensions_and_nonzero():
    cp = ControlPoint()
    cp.position_data["MLCX"] = np.array([[-5.0, 5.0], [-4.0, 4.0]])

    img = cp.get_image()

    assert img.shape[0] == 10
    assert img.shape[1] == 400
    assert img.sum() > 0


def test_controlpoint_getjawimage_clamps_bounds():
    cp = ControlPoint()
    cp.position_data["MLCX"] = np.array([[-5.0, 5.0]])
    # Flat [y1, y2]: the shape ControlPoint.from_dicom stores for a jaw pair.
    cp.position_data["ASYMY"] = np.array([-1000.0, 1000.0])

    img = cp.get_jaw_image()

    assert img.shape == (5, 400)
    assert img.sum() > 0


def test_cpinterpolator_interpolates_nonzero_segment_cc():
    """A descending (CC) segment interpolates linearly in the unwrapped native
    frame: the midpoint angle yields the midpoint of every parameter."""
    pos1 = {
        "MLCX": np.array([[-10.0, 10.0]], dtype=np.float64),
        "ASYMY": np.array([-20.0, 20.0], dtype=np.float64),
    }
    pos2 = {
        "MLCX": np.array([[-8.0, 8.0]], dtype=np.float64),
        "ASYMY": np.array([-18.0, 18.0], dtype=np.float64),
    }
    cp1 = _DummyCP(angle=10.0, cmw=0.0, position_data=pos1)
    cp2 = _DummyCP(angle=8.0, cmw=1.0, position_data=pos2)

    # Descending segment 10 -> 8, target at the midpoint 9.
    interp = interpolate_control_point(
        angle_out=9.0, cp1=cp1, cp2=cp2, angle_before=10.0, angle_after=8.0
    )

    assert interp.gantry_angle == pytest.approx(9.0)
    assert interp.cumulative_meterset_weight == pytest.approx(0.5)
    assert np.array_equal(interp.position_data["MLCX"], np.array([[-9.0, 9.0]]))
    assert np.array_equal(interp.position_data["ASYMY"], np.array([-19.0, 19.0]))


# --- A pinned window must contain the whole arc ----------------------------------------


@pytest.mark.parametrize(
    ("angles", "rotation", "start", "stop"),
    [
        ([10.0, 12.0, 14.0], "CW", 11.0, 13.0),  # cuts both ends
        ([10.0, 12.0, 14.0], "CW", 0.0, 13.0),  # cuts the end
        ([10.0, 12.0, 14.0], "CW", 11.0, 20.0),  # cuts the start
        ([14.0, 12.0, 10.0], "CC", 13.0, 11.0),  # decreasing arc, cuts both ends
    ],
)
def test_beam_interpolate_pinned_window_not_containing_the_arc_raises(
    angles, rotation, start, stop
):
    """A window that leaves part of the arc outside would drop delivered dose: refused."""
    beam = _vmat_beam(angles, rotation=rotation)

    with pytest.raises(ValueError, match="does not contain the arc"):
        beam.interpolate(InterpolationSpec(spacing_deg=1.0, start_angle=start, stop_angle=stop))


@pytest.mark.parametrize(
    ("angles", "rotation", "start", "stop"),
    [
        ([10.0, 12.0, 14.0], "CW", 10.0, 14.0),  # window == arc
        ([14.0, 12.0, 10.0], "CC", 20.0, 0.0),  # decreasing arc inside a wider window
        ([350.0, 0.0, 10.0], "CW", 340.0, 20.0),  # arc and window both cross 0 deg
    ],
)
def test_beam_interpolate_pinned_window_containing_the_arc_keeps_the_whole_delivery(
    angles, rotation, start, stop
):
    """Inside a containing window the weights still run from 0 to 1, in order."""
    beam = _vmat_beam(angles, rotation=rotation)

    out = beam.interpolate(InterpolationSpec(spacing_deg=1.0, start_angle=start, stop_angle=stop))

    weights = [cp.cumulative_meterset_weight for cp in out]
    assert weights[0] == pytest.approx(0.0)
    assert weights[-1] == pytest.approx(1.0)
    assert all(a <= b + 1e-12 for a, b in zip(weights, weights[1:], strict=False))


# --- Padding in a pinned window follows the window's order ------------------------------


def _frame_weights(out) -> list[float]:
    return [cp.cumulative_meterset_weight for cp in out]


@pytest.mark.parametrize(
    ("angles", "rotation", "start", "stop"),
    [
        ([10.0, 12.0, 14.0], "CW", 0.0, 200.0),  # arc at the window's start: long tail after it
        ([14.0, 12.0, 10.0], "CC", 200.0, 0.0),  # decreasing arc at the window's end
        ([30.0, 180.0, 330.0], "CW", 0.0, 0.0),  # full circle, both ends equally far from 0 deg
    ],
)
def test_pinned_window_padding_copies_the_first_cp_before_the_arc_and_the_last_after_it(
    angles, rotation, start, stop
):
    """Weight 0 before the arc, 1 after it: never decreasing along the frame.

    Copying the arc end nearer in angle instead would put weight 0 after an arc that sits
    near the window's start, and weight 1 before one that sits near its end.
    """
    beam = _vmat_beam(angles, rotation=rotation)

    out = beam.interpolate(InterpolationSpec(spacing_deg=1.0, start_angle=start, stop_angle=stop))

    weights = _frame_weights(out)
    assert weights[0] == pytest.approx(0.0)
    assert weights[-1] == pytest.approx(1.0)
    assert all(a <= b + 1e-12 for a, b in zip(weights, weights[1:], strict=False))
    flags = [cp.is_active for cp in out]
    first_active, last_active = flags.index(True), len(flags) - 1 - flags[::-1].index(True)
    assert all(w == pytest.approx(0.0) for w in weights[:first_active])
    assert all(w == pytest.approx(1.0) for w in weights[last_active + 1 :])
    assert all(flags[first_active : last_active + 1])  # the arc is one piece of the frame


def test_full_circle_window_starting_inside_the_arc_keeps_nearest_end_padding():
    """The arc 350 -> 10 wraps around a 0 -> 0 frame: the gap has no before/after order."""
    beam = _vmat_beam([350.0, 0.0, 10.0])

    out = beam.interpolate(InterpolationSpec(spacing_deg=10.0, start_angle=0.0, stop_angle=0.0))

    by_angle = {round(cp.gantry_angle): cp for cp in out[:-1]}
    assert by_angle[0].is_active and by_angle[10].is_active and by_angle[350].is_active
    assert by_angle[100].is_active is False
    assert by_angle[100].cumulative_meterset_weight == pytest.approx(1.0)  # nearer to the stop
    assert by_angle[300].is_active is False
    assert by_angle[300].cumulative_meterset_weight == pytest.approx(0.0)  # nearer to the start


# --- Leaf rows of beam's-eye-view images follow the leaf position boundaries ---------------


def _boundaries(widths: list[float]) -> list[float]:
    """Boundaries of a leaf bank with the given leaf widths (mm), centred on the beam axis."""
    edges = [-sum(widths) / 2]
    for width in widths:
        edges.append(edges[-1] + width)
    return edges


_EVEN_80 = _boundaries([5.0] * 80)  # the phantom's bank: 80 leaves of 5 mm
_INNER_FINE_60 = _boundaries([10.0] * 10 + [5.0] * 40 + [10.0] * 10)  # 400 mm, 5 mm inner
_NARROW_60 = _boundaries([5.0] * 14 + [2.5] * 32 + [5.0] * 14)  # 220 mm, 2.5 mm inner


def test_leaf_row_edges_without_boundaries_give_every_leaf_the_same_rows():
    edges = leaf_row_edges(3, 5)

    assert edges.tolist() == [0, 5, 10, 15, 15]  # three edges pairs, then the image height


def test_leaf_row_edges_of_an_even_5_mm_bank_equal_the_equal_row_layout():
    """The phantom's even bank: the boundaries give the same rows as the equal-row layout."""
    assert leaf_row_edges(80, 5, _EVEN_80).tolist() == leaf_row_edges(80, 5).tolist()


def test_leaf_row_edges_of_a_bank_with_wider_outer_leaves():
    """60 leaves over 400 mm: the equal-row layout would squeeze them into 300 rows."""
    edges = leaf_row_edges(60, 5, _INNER_FINE_60)

    assert edges[-1] == 400  # image height in rows = mm
    assert leaf_row_edges(60, 5)[-1] == 300
    heights = np.diff(edges[:-1]).tolist()
    assert heights == [10] * 10 + [5] * 40 + [10] * 10
    assert edges[10] == 100  # the first 5 mm leaf starts 100 mm above the axis (row 200)


def test_leaf_row_edges_of_a_bank_with_2_5_mm_leaves_tile_without_gaps():
    edges = leaf_row_edges(60, 5, _NARROW_60)

    assert edges[0] == 0
    assert edges[-1] == edges[-2] == 220  # exact total extent
    heights = np.diff(edges[:-1])
    assert heights.sum() == 220
    assert set(heights[14:46].tolist()) == {2, 3}  # 2.5 mm leaves alternate between 2 and 3
    assert heights[14:46].sum() == 80  # 32 leaves of 2.5 mm
    assert set(heights[:14].tolist()) == set(heights[46:].tolist()) == {5}


def test_leaf_row_edges_keep_the_beam_axis_on_the_middle_row_of_an_off_centre_bank():
    edges = leaf_row_edges(2, 5, [-10.0, 0.0, 30.0])

    assert edges.tolist() == [20, 30, 60, 60]  # the axis is row 30 of 60


@pytest.mark.parametrize(
    ("boundaries", "message"),
    [
        ([-5.0, 5.0], "2 leaf pairs need 3 leaf position boundaries, got 2"),
        ([-5.0, 0.0, 5.0, 10.0], "2 leaf pairs need 3 leaf position boundaries, got 4"),
        ([5.0, 0.0, -5.0], "finite and strictly ascending"),
        ([-5.0, -5.0, 5.0], "finite and strictly ascending"),
        ([-5.0, float("nan"), 5.0], "finite and strictly ascending"),
    ],
)
def test_leaf_row_edges_refuse_boundaries_that_do_not_fit(boundaries, message):
    with pytest.raises(ValueError, match=message):
        leaf_row_edges(2, 5, boundaries)


def _two_leaf_control_point() -> ControlPoint:
    cp = ControlPoint()
    cp.position_data["MLCX"] = np.array([[-5.0, 5.0], [-40.0, 40.0]])
    cp.position_data["ASYMY"] = np.array([-5.0, 5.0])
    return cp


def test_get_image_with_boundaries_draws_each_leaf_at_its_real_height():
    """A 10 mm leaf above a 30 mm leaf: rows 0-10 and 10-40, not 5 rows each."""
    cp = _two_leaf_control_point()

    img = cp.get_image(leaf_boundaries=[-20.0, -10.0, 20.0])

    assert img.shape == (40, 400)
    assert img[:10].sum() == 10 * 10  # 10 rows, opening 10 mm wide
    assert img[10:].sum() == 30 * 80  # 30 rows, opening 80 mm wide
    assert img[0, 195:205].all() and not img[0, 194] and not img[0, 205]
    assert img[39, 160:240].all()


def test_get_jaw_image_with_boundaries_matches_the_leaf_image_and_is_placed_in_mm():
    cp = _two_leaf_control_point()

    jaw = cp.get_jaw_image(leaf_boundaries=[-20.0, -10.0, 20.0])

    assert jaw.shape == cp.get_image(leaf_boundaries=[-20.0, -10.0, 20.0]).shape == (40, 400)
    open_rows = np.flatnonzero(jaw.any(axis=1))
    assert open_rows.tolist() == list(range(15, 25))  # -5..5 mm around the axis (row 20)


def test_get_image_without_boundaries_is_unchanged_and_warns_once(monkeypatch, caplog):
    monkeypatch.setattr(control_point_module, "_equal_rows_warning_logged", False)
    cp = _two_leaf_control_point()

    with caplog.at_level(logging.WARNING, logger=control_point_module.__name__):
        first = cp.get_image()
        cp.get_image()
        cp.get_jaw_image()

    assert first.shape == (10, 400)  # 5 rows per leaf
    assert first[:5].sum() == 5 * 10
    assert first[5:].sum() == 5 * 80
    warnings = [r for r in caplog.records if r.name == control_point_module.__name__]
    assert len(warnings) == 1
    assert "assumes equally wide leaves of 5 mm" in warnings[0].getMessage()


def test_get_image_with_boundaries_does_not_warn(monkeypatch, caplog):
    monkeypatch.setattr(control_point_module, "_equal_rows_warning_logged", False)
    cp = _two_leaf_control_point()

    with caplog.at_level(logging.WARNING, logger=control_point_module.__name__):
        cp.get_image(leaf_boundaries=[-20.0, -10.0, 20.0])
        cp.get_jaw_image(leaf_boundaries=[-20.0, -10.0, 20.0])

    assert [r for r in caplog.records if r.name == control_point_module.__name__] == []


@pytest.mark.parametrize("method", ["get_image", "get_jaw_image"])
def test_images_refuse_a_control_point_without_mlcx(method):
    with pytest.raises(ValueError, match="holds no MLCX positions"):
        getattr(ControlPoint(), method)()


def test_get_image_refuses_boundaries_that_do_not_fit_the_leaf_count():
    with pytest.raises(ValueError, match="2 leaf pairs need 3 leaf position boundaries"):
        _two_leaf_control_point().get_image(leaf_boundaries=[-5.0, 5.0])


# --- get_jaw_image: a jaw open to the image edge leaves the last row open --------------------


def _with_y_jaws(lower: float, upper: float) -> ControlPoint:
    cp = _two_leaf_control_point()
    cp.position_data["ASYMY"] = np.array([lower, upper])
    return cp


@pytest.mark.parametrize("jaws", [(-5.0, 5.0), (-1000.0, 1000.0), (-5.0, 7.5)])
def test_jaw_image_without_boundaries_open_to_the_edge_has_every_row_open(jaws):
    """Two 5-row leaves: 10 rows, beam axis at row 5. The last row is open too."""
    jaw = _with_y_jaws(*jaws).get_jaw_image()

    assert jaw.shape == (10, 400)
    assert np.flatnonzero(jaw.any(axis=1)).tolist() == list(range(10))


@pytest.mark.parametrize("jaws", [(-20.0, 20.0), (-25.0, 30.0)])
def test_jaw_image_with_boundaries_open_to_the_edge_has_every_row_open(jaws):
    """Boundaries -20, -10, 20: 40 rows, beam axis at row 20."""
    jaw = _with_y_jaws(*jaws).get_jaw_image(leaf_boundaries=[-20.0, -10.0, 20.0])

    assert jaw.shape == (40, 400)
    assert np.flatnonzero(jaw.any(axis=1)).tolist() == list(range(40))


@pytest.mark.parametrize(
    ("jaws", "open_rows"),
    [((-5.0, 5.0), list(range(15, 25))), ((-20.0, 0.0), list(range(0, 20))), ((3.0, 3.0), [])],
)
def test_jaw_image_inside_the_image_is_unchanged(jaws, open_rows):
    """Jaws inside the image, at the lower edge, and closed."""
    jaw = _with_y_jaws(*jaws).get_jaw_image(leaf_boundaries=[-20.0, -10.0, 20.0])

    assert np.flatnonzero(jaw.any(axis=1)).tolist() == open_rows


def test_jaw_image_with_both_jaws_beyond_one_edge_has_no_row_open():
    jaw = _with_y_jaws(500.0, 600.0).get_jaw_image(leaf_boundaries=[-20.0, -10.0, 20.0])

    assert not jaw.any()
