"""Unit tests for plan interpolation support (interpolate_plan) in Case, Patient, Preprocessor."""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from pyconvert.case import Case
from pyconvert.constants import Modality, SourceFormat
from pyconvert.handlers.plan.plan_handler import Plan
from pyconvert.patient import Patient
from pyconvert.preprocess import Preprocessor
from pyconvert.uid.set import UIDSet


def _create_mock_case_with_plan(tmp_path: Path):
    """Helper to create a Case with a mocked Plan handler."""
    case = Case(case_path=tmp_path / "test_case", source_format=SourceFormat.DICOM)
    mock_plan = MagicMock(spec=Plan)
    mock_plan.uid_set = UIDSet(sop_instance_uid="plan.sop.1")
    mock_plan.referenced_uids = {}
    case.add_handler(Modality.RTPLAN, mock_plan)
    return case, mock_plan


def test_case_preprocess_all_defaults_to_interpolate_plan_false(tmp_path):
    """Calling case.preprocess_all() defaults to interpolate_plan=False."""
    case, mock_plan = _create_mock_case_with_plan(tmp_path)

    case.preprocess_all()

    mock_plan.preprocess.assert_called_once()
    kwargs = mock_plan.preprocess.call_args.kwargs
    assert kwargs["interpolate"] is False


def test_case_preprocess_all_interpolate_plan_true(tmp_path):
    """Calling case.preprocess_all(interpolate_plan=True) passes interpolate=True to plan."""
    case, mock_plan = _create_mock_case_with_plan(tmp_path)

    case.preprocess_all(interpolate_plan=True)

    mock_plan.preprocess.assert_called_once()
    kwargs = mock_plan.preprocess.call_args.kwargs
    assert kwargs["interpolate"] is True


def test_case_preprocess_all_forwards_interpolation_knobs(tmp_path):
    """Calling case.preprocess_all with knobs passes them to plan.preprocess."""
    case, mock_plan = _create_mock_case_with_plan(tmp_path)

    case.preprocess_all(
        interpolate_plan=True,
        spacing_deg=2.5,
        start_angle=0.0,
        stop_angle=180.0,
        neutralize_inactive_cps=True,
        extra_plan_opt="custom",
    )

    mock_plan.preprocess.assert_called_once()
    kwargs = mock_plan.preprocess.call_args.kwargs
    assert kwargs["interpolate"] is True
    assert kwargs["spacing_deg"] == 2.5
    assert kwargs["start_angle"] == 0.0
    assert kwargs["stop_angle"] == 180.0
    assert kwargs["neutralize_inactive_cps"] is True
    assert kwargs["extra_plan_opt"] == "custom"


def test_case_preprocess_alias(tmp_path):
    """case.preprocess is an alias for case.preprocess_all."""
    case, mock_plan = _create_mock_case_with_plan(tmp_path)

    assert case.preprocess == case.preprocess_all
    case.preprocess(interpolate_plan=True, spacing_deg=1.0)

    mock_plan.preprocess.assert_called_once()
    kwargs = mock_plan.preprocess.call_args.kwargs
    assert kwargs["interpolate"] is True
    assert kwargs["spacing_deg"] == 1.0


def test_patient_preprocess_all_forwards_interpolate_plan(tmp_path):
    """patient.preprocess_all forwards interpolate_plan and kwargs to each case."""
    patient = Patient(patient_id="Pat001")
    case, mock_plan = _create_mock_case_with_plan(tmp_path)
    patient.add_case(case, case_id="case1")

    assert patient.preprocess == patient.preprocess_all
    patient.preprocess_all(interpolate_plan=True, spacing_deg=3.0)

    mock_plan.preprocess.assert_called_once()
    kwargs = mock_plan.preprocess.call_args.kwargs
    assert kwargs["interpolate"] is True
    assert kwargs["spacing_deg"] == 3.0


def test_preprocessor_process_case_forwards_interpolate_plan(tmp_path, monkeypatch):
    """preprocessor.process_case forwards interpolate_plan and kwargs to case.preprocess_all."""
    input_dir = tmp_path / "inputs"
    input_dir.mkdir(parents=True)
    case_folder = input_dir / "case1"
    case_folder.mkdir(parents=True)
    preprocessor = Preprocessor(input_folder=input_dir)

    fake_case, mock_plan = _create_mock_case_with_plan(tmp_path)
    monkeypatch.setattr(Case, "from_dicom", lambda **_kw: fake_case)
    monkeypatch.setattr(preprocessor, "_save_case", lambda *_a, **_kw: None)

    success = preprocessor.process_case(
        case_folder=case_folder,
        output_folder=tmp_path / "outputs",
        interpolate_plan=True,
        spacing_deg=2.0,
    )

    assert success is True
    mock_plan.preprocess.assert_called_once()
    kwargs = mock_plan.preprocess.call_args.kwargs
    assert kwargs["interpolate"] is True
    assert kwargs["spacing_deg"] == 2.0


def test_real_plan_interpolation_via_case(tmp_path, monkeypatch):
    """Integration smoke test: real Plan handler interpolated via Case.preprocess_all."""

    class _CP:
        def __init__(self, angle):
            self.gantry_angle = angle
            self.source_to_surface_distance = 1000.0
            self.cumulative_meterset_weight = 0.0
            self.position_data = {
                "MLCX": np.array([[-5.0, 5.0]], dtype=np.float64),
                "ASYMY": np.array([-10.0, 10.0], dtype=np.float64),
            }
            self.is_active = True

    class _Beam:
        def __init__(self):
            self.beam_number = 1
            self.plan_type = "VMAT"
            self.beam_info = {"NumberOfControlPoints": 2}
            self.control_points = [_CP(0.0), _CP(10.0)]

        def interpolate(self, spec):
            return [_CP(0.0), _CP(5.0), _CP(10.0)]

    monkeypatch.setattr(
        "pyconvert.handlers.plan.plan_handler.load_config",
        lambda _path: {"NUM_POINTS": 180},
    )

    real_plan = Plan()
    real_plan.uid_set = UIDSet(sop_instance_uid="real.plan.1")
    real_plan.referenced_uids = {}
    real_plan.plan_info = {"PlanLabel": "VMAT_Plan", "MachineModel": "TrueBeam"}
    real_plan.beam_sequence = [_Beam()]

    case = Case(case_path=tmp_path / "vmat_case", source_format=SourceFormat.DICOM)
    case.add_handler(Modality.RTPLAN, real_plan)

    case.preprocess_all(interpolate_plan=True, spacing_deg=5.0)

    assert real_plan.processed_plan_info["MachineModel"] == "TrueBeam"
    assert real_plan.processed_plan_info["BeamSequence"][0]["IsInterpolated"] is True
    assert real_plan.processed_plan_info["BeamSequence"][0]["NumberOfControlPoints"] == 3


def test_case_preprocess_all_reads_interpolate_plan_from_config(tmp_path, monkeypatch):
    """When interpolate_plan is None, case.preprocess_all reads INTERPOLATE_PLAN from config."""
    monkeypatch.setattr(
        "pyconvert.case.load_config",
        lambda _path: {
            "OUTPUT_SIZE": [1, 1, 1],
            "VOXEL_SIZE": [1, 1, 1],
            "INTERPOLATE_PLAN": True,
        },
    )
    case, mock_plan = _create_mock_case_with_plan(tmp_path)

    case.preprocess_all(interpolate_plan=None)

    mock_plan.preprocess.assert_called_once()
    kwargs = mock_plan.preprocess.call_args.kwargs
    assert kwargs["interpolate"] is True


def test_case_preprocess_all_explicit_false_overrides_config(tmp_path, monkeypatch):
    """Explicit interpolate_plan=False overrides config INTERPOLATE_PLAN=True."""
    monkeypatch.setattr(
        "pyconvert.case.load_config",
        lambda _path: {
            "OUTPUT_SIZE": [1, 1, 1],
            "VOXEL_SIZE": [1, 1, 1],
            "INTERPOLATE_PLAN": True,
        },
    )
    case, mock_plan = _create_mock_case_with_plan(tmp_path)

    case.preprocess_all(interpolate_plan=False)

    mock_plan.preprocess.assert_called_once()
    kwargs = mock_plan.preprocess.call_args.kwargs
    assert kwargs["interpolate"] is False


def test_case_preprocess_all_explicit_true_overrides_config(tmp_path, monkeypatch):
    """Explicit interpolate_plan=True overrides config INTERPOLATE_PLAN=False."""
    monkeypatch.setattr(
        "pyconvert.case.load_config",
        lambda _path: {
            "OUTPUT_SIZE": [1, 1, 1],
            "VOXEL_SIZE": [1, 1, 1],
            "INTERPOLATE_PLAN": False,
        },
    )
    case, mock_plan = _create_mock_case_with_plan(tmp_path)

    case.preprocess_all(interpolate_plan=True)

    mock_plan.preprocess.assert_called_once()
    kwargs = mock_plan.preprocess.call_args.kwargs
    assert kwargs["interpolate"] is True
