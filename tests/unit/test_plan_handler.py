import json
import logging
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pydicom
import pytest

from pyconvert.handlers.plan.plan_handler import Plan, _build_interpolation_spec
from pyconvert.uid.set import UIDSet


def test_plan_from_dicom_returns_empty_when_no_files(monkeypatch, tmp_path):
    class ReaderEmpty:
        def __init__(self, _path, DICOM_module):
            self.dcm_files = []

    monkeypatch.setattr("pyconvert.handlers.plan.plan_handler.DataReader", ReaderEmpty)

    handlers = Plan.from_dicom(tmp_path)
    assert handlers == []


def test_plan_from_dicom_creates_one_handler_per_file(monkeypatch, tmp_path):
    dcm_files = [SimpleNamespace(tag="a"), SimpleNamespace(tag="b")]

    class ReaderWithFiles:
        def __init__(self, _path, DICOM_module):
            self.dcm_files = dcm_files

    calls = []

    def _fake_load(self, dcm):
        calls.append(dcm.tag)
        self.processed_plan_info = {"loaded": dcm.tag}

    monkeypatch.setattr("pyconvert.handlers.plan.plan_handler.DataReader", ReaderWithFiles)
    monkeypatch.setattr("pyconvert.handlers.plan.plan_handler.Plan._load_dicom_file", _fake_load)

    handlers = Plan.from_dicom(tmp_path)

    assert len(handlers) == 2
    assert calls == ["a", "b"]
    assert [h.source_format for h in handlers] == ["dicom", "dicom"]


def test_plan_from_json_loads_uid_metadata_when_present(tmp_path):
    json_path = tmp_path / "plan.json"
    payload = {
        "PlanLabel": "P1",
        "_uid_set": {
            "SOPInstanceUID": "1.2.3",
            "SeriesInstanceUID": "1.2.4",
            "StudyInstanceUID": "1.2.5",
            "FrameOfReferenceUID": "1.2.6",
        },
        "_referenced_uids": {"ReferencedStructureSetSOPInstanceUID": "9.9.9"},
    }
    json_path.write_text(json.dumps(payload))

    plan = Plan.from_json(json_path)

    assert plan.plan_info == {"PlanLabel": "P1"}
    assert plan.uid_set == UIDSet(
        sop_instance_uid="1.2.3",
        series_instance_uid="1.2.4",
        study_instance_uid="1.2.5",
        frame_of_reference_uid="1.2.6",
    )
    assert plan.referenced_uids == {"ReferencedStructureSetSOPInstanceUID": "9.9.9"}


def test_plan_from_json_generates_uids_when_missing(tmp_path):
    json_path = tmp_path / "plan.json"
    json_path.write_text(json.dumps({"PlanLabel": "P2"}))

    plan = Plan.from_json(json_path)

    assert plan.plan_info == {"PlanLabel": "P2"}
    assert plan.uid_set.sop_instance_uid is not None


def test_plan_set_reference_merges_dose_and_warns_on_new_uid():
    plan = Plan()
    plan.referenced_uids = {
        "ReferencedStructureSetSOPInstanceUID": "struct-old",
        "ReferencedDoseSOPInstanceUID": "dose-old",
    }

    struct = SimpleNamespace(uid_set=UIDSet(sop_instance_uid="struct-new"))
    dose_new = SimpleNamespace(uid_set=UIDSet(sop_instance_uid="dose-new"))

    with pytest.warns(UserWarning) as warning_records:
        plan.set_reference(referenced_structure_set=struct, referenced_dose=[dose_new])

    assert len(warning_records) == 2
    assert plan.referenced_uids["ReferencedStructureSetSOPInstanceUID"] == "struct-new"
    merged = plan.referenced_uids["ReferencedDoseSOPInstanceUID"]
    assert isinstance(merged, list)
    assert sorted(merged) == ["dose-new", "dose-old"]


def test_plan_empty_preprocess_raises():
    plan = Plan.empty(patient_id="abc")

    with pytest.raises(ValueError, match="empty plans"):
        plan.preprocess(config_path="config.json")


def test_plan_from_json_requires_exactly_one_source(tmp_path):
    with pytest.raises(ValueError, match="Either json_path or plan_dict"):
        Plan.from_json()

    with pytest.raises(ValueError, match="Only one of json_path or plan_dict"):
        Plan.from_json(json_path=tmp_path / "plan.json", plan_dict={"PlanLabel": "P"})


def test_plan_from_json_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        Plan.from_json(tmp_path / "missing.json")


def test_plan_from_json_plan_dict_loads_beamsequence():
    plan_dict = {
        "PlanLabel": "P3",
        "BeamSequence": [
            {
                "NumberOfControlPoints": 1,
                "LeafPairs": 1,
                "BeamType": "DYNAMIC",
                "BeamMeterset": 100.0,
                "Isocenter": [0.0, 0.0, 0.0],
                "NominalBeamEnergy": "6MV",
                "RadiationType": "PHOTON",
                "SourceAxisDistance": 1000.0,
                "GantryRotationDirection": "CW",
                "BeamLimitingDeviceAngle": 0.0,
                "PlanType": "VMAT",
                "PatientPosition": "HFS",
                "GantryAngles": [0.0],
                "CumulativeMetersetWeights": [0.0],
                "SourceToSurfaceDistances": [900.0],
                "MLCX": [[[-10.0, 10.0]]],
                "ASYMY": [[-20.0, 20.0]],
                "IsActive": [True],
            }
        ],
    }

    plan = Plan.from_json(plan_dict=plan_dict)

    assert plan.data_path is None
    assert plan.plan_info["PlanLabel"] == "P3"
    assert len(plan.beam_sequence) == 1
    assert len(plan.beam_sequence[0].control_points) == 1


def test_plan_get_data_raises_for_non_dicom():
    plan = Plan.from_json(plan_dict={"PlanLabel": "P4"})

    with pytest.raises(ValueError, match="DICOM source format"):
        plan.get_data()


def _target_dose_ref(
    *,
    dose_reference_number=1,
    referenced_roi_number=3,
    structure_type="VOLUME",
    target_prescription_dose=60.0,
):
    """Build a synthetic TARGET DoseReference item (pydicom-attribute-like).

    Uses SimpleNamespace so getattr(..., default) behaves like a real pydicom
    Dataset (an absent attribute is simply not set). Pass ``target_prescription_dose
    =None`` to omit the dose from the item.
    """
    ns = SimpleNamespace(
        DoseReferenceType="TARGET",
        DoseReferenceNumber=dose_reference_number,
        DoseReferenceStructureType=structure_type,
    )
    if referenced_roi_number is not None:
        ns.ReferencedROINumber = referenced_roi_number
    if target_prescription_dose is not None:
        ns.TargetPrescriptionDose = target_prescription_dose
    return ns


def test_check_prescription_single_target():
    """A single TARGET yields one entry with the DICOM number/roi/type/dose."""
    plan = Plan()
    plan.dcm_plan = SimpleNamespace(DoseReferenceSequence=[_target_dose_ref()])

    result = plan.check_prescription()

    assert result == [
        {
            "dose_reference_number": 1,
            "referenced_roi_number": 3,
            "structure_type": "VOLUME",
            "dose": 60.0,
        }
    ]


def test_check_prescription_multi_target_sib():
    """A multi-target SIB plan yields one entry per target at distinct doses."""
    plan = Plan()
    plan.dcm_plan = SimpleNamespace(
        DoseReferenceSequence=[
            _target_dose_ref(
                dose_reference_number=1, referenced_roi_number=3, target_prescription_dose=60.0
            ),
            _target_dose_ref(
                dose_reference_number=2, referenced_roi_number=4, target_prescription_dose=54.0
            ),
        ]
    )

    result = plan.check_prescription()

    assert result == [
        {
            "dose_reference_number": 1,
            "referenced_roi_number": 3,
            "structure_type": "VOLUME",
            "dose": 60.0,
        },
        {
            "dose_reference_number": 2,
            "referenced_roi_number": 4,
            "structure_type": "VOLUME",
            "dose": 54.0,
        },
    ]


def test_check_prescription_dose_from_fraction_group_reference():
    """A TARGET without an item dose is resolved via the FractionGroup ref link."""
    plan = Plan()
    plan.dcm_plan = SimpleNamespace(
        DoseReferenceSequence=[
            _target_dose_ref(dose_reference_number=7, target_prescription_dose=None)
        ],
        FractionGroupSequence=[
            SimpleNamespace(
                ReferencedDoseReferenceSequence=[
                    SimpleNamespace(ReferencedDoseReferenceNumber=7, TargetPrescriptionDose=45.0)
                ]
            )
        ],
    )

    result = plan.check_prescription()

    assert result == [
        {
            "dose_reference_number": 7,
            "referenced_roi_number": 3,
            "structure_type": "VOLUME",
            "dose": 45.0,
        }
    ]


def test_check_prescription_target_without_dose_warns_and_records_none(caplog):
    """A TARGET with no dose anywhere records dose=None and warns (never raises)."""
    plan = Plan()
    plan.dcm_plan = SimpleNamespace(
        DoseReferenceSequence=[
            _target_dose_ref(dose_reference_number=2, target_prescription_dose=None)
        ]
    )

    with caplog.at_level(logging.WARNING, logger="pyconvert.handlers.plan.plan_handler"):
        result = plan.check_prescription()

    assert result == [
        {
            "dose_reference_number": 2,
            "referenced_roi_number": 3,
            "structure_type": "VOLUME",
            "dose": None,
        }
    ]
    assert "No prescribed dose" in caplog.text


def test_check_prescription_no_dose_reference_sequence_returns_empty():
    """A prescription-less / non-TPS plan yields [] and never raises."""
    plan = Plan()
    plan.dcm_plan = SimpleNamespace()  # no DoseReferenceSequence at all

    assert plan.check_prescription() == []

    # An empty sequence is equally defensive.
    plan.dcm_plan = SimpleNamespace(DoseReferenceSequence=[])
    assert plan.check_prescription() == []


def test_check_prescription_excludes_non_target_references():
    """OAR (DoseReferenceType != TARGET) references are excluded, targets kept."""
    oar = SimpleNamespace(
        DoseReferenceType="ORGAN_AT_RISK",
        DoseReferenceNumber=9,
        DoseReferenceStructureType="VOLUME",
        ReferencedROINumber=5,
        TargetPrescriptionDose=20.0,
    )
    plan = Plan()
    plan.dcm_plan = SimpleNamespace(DoseReferenceSequence=[oar, _target_dose_ref()])

    result = plan.check_prescription()

    assert result == [
        {
            "dose_reference_number": 1,
            "referenced_roi_number": 3,
            "structure_type": "VOLUME",
            "dose": 60.0,
        }
    ]


def _beam_position(beam_file: SimpleNamespace, setups: list) -> str | None:
    """Run ``get_patient_position`` for one beam and return what was stored."""
    beam = SimpleNamespace(beam_file=beam_file, beam_info={})
    plan = Plan()
    plan.dcm_plan = SimpleNamespace(PatientSetupSequence=setups)
    plan.beam_sequence = [beam]

    plan.get_patient_position()

    assert "PatientPosition" in beam.beam_info  # always set, also when not stated
    return beam.beam_info["PatientPosition"]


@pytest.mark.parametrize(
    ("beam_file", "setups"),
    [
        (SimpleNamespace(), []),  # the beam references no setup
        (  # no setup has the referenced number
            SimpleNamespace(ReferencedPatientSetupNumber=2),
            [SimpleNamespace(PatientSetupNumber=1, PatientPosition="HFS")],
        ),
        (  # the setup describes the position in free text only
            SimpleNamespace(ReferencedPatientSetupNumber=1),
            [SimpleNamespace(PatientSetupNumber=1, PatientAdditionalPosition="on belly board")],
        ),
        (  # the tag is present but empty
            SimpleNamespace(ReferencedPatientSetupNumber=1),
            [SimpleNamespace(PatientSetupNumber=1, PatientPosition="")],
        ),
    ],
)
def test_plan_patient_position_not_stated_is_none_not_a_placeholder(beam_file, setups):
    assert _beam_position(beam_file, setups) is None


def test_plan_patient_position_is_taken_from_the_referenced_setup_only():
    setups = [
        SimpleNamespace(PatientSetupNumber=1, PatientPosition="HFS"),
        SimpleNamespace(PatientSetupNumber=2, PatientPosition="HFP"),
    ]

    assert _beam_position(SimpleNamespace(ReferencedPatientSetupNumber="2"), setups) == "HFP"


def test_plan_get_patient_position_reads_setup():
    beam = SimpleNamespace(
        beam_file=SimpleNamespace(ReferencedPatientSetupNumber=2),
        beam_info={},
    )
    setup = SimpleNamespace(PatientSetupNumber=2, PatientPosition="HFS")

    plan = Plan()
    plan.dcm_plan = SimpleNamespace(PatientSetupSequence=[setup])
    plan.beam_sequence = [beam]

    plan.get_patient_position()

    assert beam.beam_info["PatientPosition"] == "HFS"


def test_plan_preprocess_interpolates_vmat(monkeypatch):
    class _CP:
        def __init__(self, angle):
            self.gantry_angle = angle
            self.source_to_surface_distance = 900.0
            self.cumulative_meterset_weight = 0.0
            self.position_data = {
                "MLCX": np.array([[-1.0, 1.0]], dtype=np.float64),
                "ASYMY": np.array([-2.0, 2.0], dtype=np.float64),
            }
            self.is_active = True

    class _Beam:
        def __init__(self):
            self.beam_number = 7
            self.plan_type = "VMAT"
            self.beam_info = {"NumberOfControlPoints": 1}
            self.control_points = [_CP(0.0)]

        def interpolate(self, spec):
            return [_CP(10.0) for _ in range(spec.num_points)]

    def _fake_load_config(_path):
        return {"NUM_POINTS": 3}

    monkeypatch.setattr("pyconvert.handlers.plan.plan_handler.load_config", _fake_load_config)

    plan = Plan()
    plan.plan_info = {"PlanLabel": "P5", "MachineModel": "TrueBeam"}
    plan.beam_sequence = [_Beam()]

    out = plan.preprocess(config_path="config.json", interpolate=True)

    assert out["MachineModel"] == "TrueBeam"
    assert out["BeamSequence"][0]["NumberOfControlPoints"] == 3
    assert len(out["BeamSequence"][0]["GantryAngles"]) == 3


def test_plan_preprocess_default_does_not_interpolate_vmat(monkeypatch):
    """The default (``interpolate=False``) leaves VMAT control points untouched.

    With 2 stored control points and a config that would interpolate to 3, ``preprocess``
    without ``interpolate`` never calls ``beam.interpolate``, keeps 2 control points and
    gantry angles, and sets ``IsInterpolated`` to False.
    """

    class _CP:
        def __init__(self, angle):
            self.gantry_angle = angle
            self.source_to_surface_distance = 900.0
            self.cumulative_meterset_weight = 0.0
            self.position_data = {
                "MLCX": np.array([[-1.0, 1.0]], dtype=np.float64),
                "ASYMY": np.array([-2.0, 2.0], dtype=np.float64),
            }
            self.is_active = True

    class _Beam:
        def __init__(self):
            self.beam_number = 9
            self.plan_type = "VMAT"
            self.beam_info = {"NumberOfControlPoints": 2}
            self.control_points = [_CP(0.0), _CP(180.0)]
            self.interpolate_called = False

        def interpolate(self, spec):
            self.interpolate_called = True
            return [_CP(10.0) for _ in range(spec.num_points)]

    monkeypatch.setattr(
        "pyconvert.handlers.plan.plan_handler.load_config",
        lambda _path: {"NUM_POINTS": 3},
    )

    beam = _Beam()
    plan = Plan()
    plan.plan_info = {"PlanLabel": "P-default"}
    plan.beam_sequence = [beam]

    # No interpolate kwarg -> exercises the shipped default.
    out = plan.preprocess(config_path="config.json")

    assert beam.interpolate_called is False
    assert out["BeamSequence"][0]["IsInterpolated"] is False
    assert out["BeamSequence"][0]["NumberOfControlPoints"] == 2
    assert len(out["BeamSequence"][0]["GantryAngles"]) == 2


def test_plan_preprocess_serializes_full_bld_set(monkeypatch):
    """preprocess emits all six beam-limiting device keys per beam: a device present in
    the CPs' position_data becomes a per-CP list; an absent device becomes ``None``."""

    class _CP:
        def __init__(self, angle):
            self.gantry_angle = angle
            self.source_to_surface_distance = 900.0
            self.cumulative_meterset_weight = 0.0
            # Beam carries MLCX + ASYMX + ASYMY (a Varian-style set); MLCY/X/Y absent.
            self.position_data = {
                "MLCX": np.array([[-1.0, 1.0]], dtype=np.float64),
                "ASYMX": np.array([-20.0, 20.0], dtype=np.float64),
                "ASYMY": np.array([-2.0, 2.0], dtype=np.float64),
            }
            self.is_active = True

    class _Beam:
        def __init__(self):
            self.beam_number = 3
            self.plan_type = "VMAT"
            self.beam_info = {"NumberOfControlPoints": 2}
            self.control_points = [_CP(0.0), _CP(180.0)]

        def interpolate(self, spec):  # pragma: no cover - default path doesn't call
            raise AssertionError("interpolate must not run on the default path")

    monkeypatch.setattr(
        "pyconvert.handlers.plan.plan_handler.load_config",
        lambda _path: {"NUM_POINTS": 3},
    )

    plan = Plan()
    plan.plan_info = {"PlanLabel": "P-bld"}
    plan.beam_sequence = [_Beam()]

    out = plan.preprocess(config_path="config.json")
    beam = out["BeamSequence"][0]

    # Present devices -> per-CP lists (one entry per control point).
    assert beam["MLCX"] == [[[-1.0, 1.0]], [[-1.0, 1.0]]]
    assert beam["ASYMX"] == [[-20.0, 20.0], [-20.0, 20.0]]
    assert beam["ASYMY"] == [[-2.0, 2.0], [-2.0, 2.0]]

    # Absent devices -> explicit None (the key is present, value is None).
    assert beam["MLCY"] is None
    assert beam["X"] is None
    assert beam["Y"] is None


def test_plan_preprocess_skips_interpolation_for_non_vmat(caplog, monkeypatch):
    class _CP:
        def __init__(self):
            self.gantry_angle = 0.0
            self.source_to_surface_distance = 900.0
            self.cumulative_meterset_weight = 0.0
            self.position_data = {
                "MLCX": np.array([[-1.0, 1.0]], dtype=np.float64),
                "ASYMY": np.array([-2.0, 2.0], dtype=np.float64),
            }
            self.is_active = True

    class _Beam:
        def __init__(self):
            self.beam_number = 1
            self.plan_type = "IMRT"
            self.beam_info = {"NumberOfControlPoints": 1}
            self.control_points = [_CP()]

    monkeypatch.setattr(
        "pyconvert.handlers.plan.plan_handler.load_config",
        lambda _path: {"NUM_POINTS": 3},
    )

    plan = Plan()
    plan.plan_info = {"PlanLabel": "P6"}
    plan.beam_sequence = [_Beam()]

    with caplog.at_level(logging.WARNING, logger="pyconvert.handlers.plan.plan_handler"):
        out = plan.preprocess(config_path="config.json", interpolate=True)

    assert "not VMAT" in caplog.text
    assert len(out["BeamSequence"][0]["GantryAngles"]) == 1


def test_plan_save_json_calls_preprocess_when_needed(monkeypatch, tmp_path):
    plan = Plan()
    plan.processed = False
    plan.plan_info = {"PlanLabel": "P7"}

    def _fake_preprocess(*_args, **_kwargs):
        plan.processed_plan_info = {"PlanLabel": "P7", "BeamSequence": []}
        plan.processed = True
        return plan.processed_plan_info

    monkeypatch.setattr(plan, "preprocess", _fake_preprocess)

    plan.save_json(tmp_path)

    saved = json.loads((tmp_path / "plan.json").read_text())
    assert saved["PlanLabel"] == "P7"


class _MalformedSeq:
    """A truthy, sized sequence-like object that raises when indexed/iterated.

    Models a present-but-malformed referenced sequence: the length check passes
    but element access fails, exercising the narrowed except.
    """

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index):
        raise IndexError("malformed referenced sequence")

    def __iter__(self):
        raise IndexError("malformed referenced sequence")


def test_extract_referenced_uids_wellformed_struct_and_multi_dose():
    """A well-formed RTPLAN extracts the struct ref and a multi-dose list."""
    plan = Plan()
    dcm = SimpleNamespace(
        ReferencedStructureSetSequence=[SimpleNamespace(ReferencedSOPInstanceUID="struct.1")],
        ReferencedDoseSequence=[
            SimpleNamespace(ReferencedSOPInstanceUID="dose.1"),
            SimpleNamespace(ReferencedSOPInstanceUID="dose.2"),
        ],
    )

    plan._extract_referenced_uids(dcm)

    assert plan.referenced_uids["ReferencedStructureSetSOPInstanceUID"] == "struct.1"
    # Multiple dose refs are stored as a list.
    assert plan.referenced_uids["ReferencedDoseSOPInstanceUID"] == ["dose.1", "dose.2"]


def test_extract_referenced_uids_single_dose_stored_as_string():
    """A single dose ref is stored as a bare string, not a list."""
    plan = Plan()
    dcm = SimpleNamespace(
        ReferencedDoseSequence=[SimpleNamespace(ReferencedSOPInstanceUID="dose.only")],
    )

    plan._extract_referenced_uids(dcm)

    assert plan.referenced_uids["ReferencedDoseSOPInstanceUID"] == "dose.only"


def test_extract_referenced_uids_malformed_struct_debug_logs(caplog):
    """A present-but-malformed struct-ref sequence debug-logs, does not crash."""
    plan = Plan()
    dcm = SimpleNamespace(ReferencedStructureSetSequence=_MalformedSeq())

    with caplog.at_level(logging.DEBUG, logger="pyconvert.handlers.plan.plan_handler"):
        plan._extract_referenced_uids(dcm)

    assert "ReferencedStructureSetSOPInstanceUID" not in plan.referenced_uids
    assert any(
        record.levelno == logging.DEBUG and "ReferencedStructureSetSequence" in record.getMessage()
        for record in caplog.records
    )


def test_extract_referenced_uids_malformed_dose_debug_logs(caplog):
    """A present-but-malformed dose-ref sequence debug-logs, does not crash."""
    plan = Plan()
    dcm = SimpleNamespace(ReferencedDoseSequence=_MalformedSeq())

    with caplog.at_level(logging.DEBUG, logger="pyconvert.handlers.plan.plan_handler"):
        plan._extract_referenced_uids(dcm)

    assert "ReferencedDoseSOPInstanceUID" not in plan.referenced_uids
    assert any(
        record.levelno == logging.DEBUG and "ReferencedDoseSequence" in record.getMessage()
        for record in caplog.records
    )


def test_extract_referenced_uids_absent_sequences_are_silent(caplog):
    """No referenced struct and no calculated dose: nothing logged, nothing set.

    A plan with no referenced dose (e.g. no dose was calculated) is a legitimate
    state, not a dropped link, so it must stay completely silent.
    """
    plan = Plan()
    dcm = SimpleNamespace()  # neither referenced sequence present

    with caplog.at_level(logging.DEBUG, logger="pyconvert.handlers.plan.plan_handler"):
        plan._extract_referenced_uids(dcm)

    assert plan.referenced_uids == {}
    assert caplog.records == []


# --- Interpolation-spec resolution: kwargs + optional config keys ---


def _resolve(config, **overrides):
    """Call _build_interpolation_spec with all-None knob defaults except overrides."""
    knobs = {
        "num_points": None,
        "spacing_deg": None,
        "angles": None,
        "start_angle": None,
        "stop_angle": None,
        "neutralize_inactive_cps": None,
    }
    knobs.update(overrides)
    return _build_interpolation_spec(config, **knobs)


def test_build_interpolation_spec_defaults_to_config_num_points():
    """Absent all knobs and any optional config key, NUM_POINTS is the default."""
    spec = _resolve({"NUM_POINTS": 180})
    assert spec.num_points == 180
    assert spec.spacing_deg is None
    assert spec.start_angle is None and spec.stop_angle is None
    assert spec.neutralize_inactive_cps is False


def test_build_interpolation_spec_config_spacing_selects_spacing_mode():
    """An optional SPACING_DEG config key switches the default mode to spacing."""
    spec = _resolve({"NUM_POINTS": 180, "SPACING_DEG": 2.0})
    assert spec.spacing_deg == 2.0
    assert spec.num_points is None


def test_build_interpolation_spec_kwargs_override_config():
    """Explicit kwargs win over the config keys."""
    # num_points kwarg overrides the config default.
    assert _resolve({"NUM_POINTS": 180}, num_points=90).num_points == 90
    # spacing_deg kwarg wins even over a config SPACING_DEG.
    spec = _resolve({"NUM_POINTS": 180, "SPACING_DEG": 5.0}, spacing_deg=2.0)
    assert spec.spacing_deg == 2.0
    assert spec.num_points is None


def test_build_interpolation_spec_window_and_neutralize_from_config_and_kwargs():
    """Pinned window + neutralize resolve from config, and kwargs override them."""
    spec = _resolve(
        {"NUM_POINTS": 180, "START_ANGLE": 0.0, "STOP_ANGLE": 360.0, "NEUTRALIZE_INACTIVE": True}
    )
    assert spec.start_angle == 0.0 and spec.stop_angle == 360.0
    assert spec.neutralize_inactive_cps is True
    # A kwarg overrides the config neutralize flag.
    spec2 = _resolve(
        {"NUM_POINTS": 180, "NEUTRALIZE_INACTIVE": True}, neutralize_inactive_cps=False
    )
    assert spec2.neutralize_inactive_cps is False


def test_plan_preprocess_threads_spacing_kwarg_to_beam(monkeypatch):
    """preprocess(interpolate=True, spacing_deg=...) passes a spacing spec to the beam."""
    captured = {}

    class _CP:
        def __init__(self, angle):
            self.gantry_angle = angle
            self.source_to_surface_distance = 900.0
            self.cumulative_meterset_weight = 0.0
            self.position_data = {
                "MLCX": np.array([[-1.0, 1.0]], dtype=np.float64),
                "ASYMY": np.array([-2.0, 2.0], dtype=np.float64),
            }
            self.is_active = True

    class _Beam:
        def __init__(self):
            self.beam_number = 1
            self.plan_type = "VMAT"
            self.beam_info = {"NumberOfControlPoints": 2}
            self.control_points = [_CP(0.0), _CP(10.0)]

        def interpolate(self, spec):
            captured["spec"] = spec
            return [_CP(0.0), _CP(5.0), _CP(10.0)]

    monkeypatch.setattr(
        "pyconvert.handlers.plan.plan_handler.load_config",
        lambda _path: {"NUM_POINTS": 180},
    )
    plan = Plan()
    plan.plan_info = {"PlanLabel": "P-spacing"}
    plan.beam_sequence = [_Beam()]

    out = plan.preprocess(config_path="config.json", interpolate=True, spacing_deg=2.0)

    assert captured["spec"].spacing_deg == 2.0
    assert captured["spec"].num_points is None
    assert out["BeamSequence"][0]["NumberOfControlPoints"] == 3


def test_plan_preprocess_machine_model_not_provided_is_none(monkeypatch):
    """When plan_info does not provide MachineModel, it is None (not a placeholder text)."""
    monkeypatch.setattr(
        "pyconvert.handlers.plan.plan_handler.load_config",
        lambda _path: {"NUM_POINTS": 3},
    )
    plan = Plan()
    plan.plan_info = {"PlanLabel": "P-unknown"}
    plan.beam_sequence = []

    out = plan.preprocess(config_path="config.json", interpolate=False)
    assert out["MachineModel"] is None


def test_plan_preprocess_uses_config_interpolate_plan_when_interpolate_is_none(monkeypatch):
    """When interpolate=None, Plan.preprocess reads INTERPOLATE_PLAN from config."""

    class _CP:
        def __init__(self, angle):
            self.gantry_angle = angle
            self.source_to_surface_distance = 1000.0
            self.cumulative_meterset_weight = 0.0
            self.position_data = {
                "MLCX": np.array([[-1.0, 1.0]], dtype=np.float64),
                "ASYMY": np.array([-2.0, 2.0], dtype=np.float64),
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
        lambda _path: {"INTERPOLATE_PLAN": True, "NUM_POINTS": 3},
    )
    plan = Plan()
    plan.plan_info = {"PlanLabel": "P-cfg-interp", "MachineModel": "Elekta"}
    plan.beam_sequence = [_Beam()]

    # interpolate=None -> should read INTERPOLATE_PLAN=True from config
    out = plan.preprocess(config_path="config.json", interpolate=None)
    assert out["MachineModel"] == "Elekta"
    assert out["BeamSequence"][0]["IsInterpolated"] is True
    assert out["BeamSequence"][0]["NumberOfControlPoints"] == 3

    # Explicit interpolate=False overrides config INTERPOLATE_PLAN=True
    out_override = plan.preprocess(config_path="config.json", interpolate=False)
    assert out_override["BeamSequence"][0]["IsInterpolated"] is False
    assert out_override["BeamSequence"][0]["NumberOfControlPoints"] == 2


# --- Beam meterset resolution (BeamNumber <-> ReferencedBeamNumber) -----------------


def _phantom_plan_dataset(dicom_filepath):
    """Read the MrAlderson/Case1 RTPLAN (one treatment beam, number 1, 390 MU).

    Args:
        dicom_filepath: Session fixture pointing at ``tests/example_data/dicom``.

    Returns:
        The RT Plan dataset, freshly read so each test may mutate it in memory.
    """
    plan_files = sorted((dicom_filepath / "MrAlderson" / "Case1").glob("RP*.dcm"))
    assert len(plan_files) == 1
    return pydicom.dcmread(plan_files[0])


def _loaded_metersets(dataset) -> dict[int, float]:
    """Load a plan dataset and return ``{beam_number: beam_meterset}`` of its beams."""
    plan = Plan()
    plan._load_dicom_file(dataset)
    return {int(beam.beam_number): float(beam.beam_meterset) for beam in plan.beam_sequence}


def test_load_dicom_resolves_meterset_by_beam_number_not_position(dicom_filepath):
    """A fraction group listing beams in another order must not swap their MU."""
    ds = _phantom_plan_dataset(dicom_filepath)
    second_beam = deepcopy(ds.BeamSequence[0])
    second_beam.BeamNumber = 2
    ds.BeamSequence = [ds.BeamSequence[0], second_beam, *ds.BeamSequence[1:]]
    fraction_group = ds.FractionGroupSequence[0]
    second_ref = deepcopy(fraction_group.ReferencedBeamSequence[0])
    second_ref.ReferencedBeamNumber = 2
    second_ref.BeamMeterset = 111.0
    # Beam 2 is referenced first: legal DICOM, so the lookup must go by beam number.
    fraction_group.ReferencedBeamSequence = [second_ref, *fraction_group.ReferencedBeamSequence]

    assert _loaded_metersets(ds) == {1: 390.0, 2: 111.0}


def test_load_dicom_resolves_meterset_when_setup_beams_precede_treatment_beam(dicom_filepath):
    """Setup beams ahead of the treatment beam in BeamSequence must not shift the lookup."""
    ds = _phantom_plan_dataset(dicom_filepath)
    beams = list(ds.BeamSequence)
    assert beams[0].TreatmentDeliveryType == "TREATMENT"
    ds.BeamSequence = [*beams[1:], beams[0]]

    assert _loaded_metersets(ds) == {1: 390.0}


def test_load_dicom_raises_when_treatment_beam_has_no_meterset(dicom_filepath):
    """A treatment beam whose fraction-group entry lacks BeamMeterset raises."""
    ds = _phantom_plan_dataset(dicom_filepath)
    del ds.FractionGroupSequence[0].ReferencedBeamSequence[0].BeamMeterset

    with pytest.raises(ValueError, match="treatment beam 1 has no BeamMeterset"):
        Plan()._load_dicom_file(ds)


# --- BeamNumber is serialized per beam and survives the JSON form -------------------


def _phantom_plan_with_treatment_beam_number(dicom_filepath, number: int):
    """The phantom plan with its treatment beam (and fraction-group reference) renumbered."""
    ds = _phantom_plan_dataset(dicom_filepath)
    ds.BeamSequence[0].BeamNumber = number
    ds.FractionGroupSequence[0].ReferencedBeamSequence[0].ReferencedBeamNumber = number
    return ds


def test_preprocess_serializes_the_source_beam_number(dicom_filepath):
    plan = Plan()
    plan._load_dicom_file(_phantom_plan_with_treatment_beam_number(dicom_filepath, 5))

    info = plan.preprocess(interpolate=False)

    assert [beam["BeamNumber"] for beam in info["BeamSequence"]] == [5]


def test_beam_number_survives_the_json_form(dicom_filepath):
    plan = Plan()
    plan._load_dicom_file(_phantom_plan_with_treatment_beam_number(dicom_filepath, 5))
    info = json.loads(json.dumps(plan.preprocess(interpolate=False)))

    reloaded = Plan.from_dict(info)

    assert [beam.beam_number for beam in reloaded.beam_sequence] == [5]
    assert reloaded.preprocess(interpolate=False)["BeamSequence"][0]["BeamNumber"] == 5


def test_plan_json_without_beam_number_keeps_the_legacy_index_fallback(dicom_filepath):
    plan = Plan()
    plan._load_dicom_file(_phantom_plan_dataset(dicom_filepath))
    info = json.loads(json.dumps(plan.preprocess(interpolate=False)))
    for beam in info["BeamSequence"]:
        del beam["BeamNumber"]  # a plan.json written before the key existed

    reloaded = Plan.from_dict(info)

    assert [beam.beam_number for beam in reloaded.beam_sequence] == [0]
    assert reloaded.preprocess(interpolate=False)["BeamSequence"][0]["BeamNumber"] is None


# --- Optional DICOM content the loader must accept ----------------------------------


def _loaded(dataset) -> Plan:
    plan = Plan()
    plan._load_dicom_file(dataset)
    return plan


def test_plan_without_source_to_surface_distance_loads_and_serializes_none(dicom_filepath):
    """SourceToSurfaceDistance is optional: its absence is recorded as None, end to end."""
    ds = _phantom_plan_dataset(dicom_filepath)
    for beam in ds.BeamSequence:
        for cp in beam.ControlPointSequence:
            if "SourceToSurfaceDistance" in cp:
                del cp.SourceToSurfaceDistance

    plan = _loaded(ds)
    info = plan.preprocess(interpolate=False)

    distances = info["BeamSequence"][0]["SourceToSurfaceDistances"]
    assert len(distances) == 76 and all(d is None for d in distances)
    # ... through the JSON form ...
    reloaded = Plan.from_dict(json.loads(json.dumps(info)))
    again = reloaded.preprocess(interpolate=False)["BeamSequence"][0]["SourceToSurfaceDistances"]
    assert len(again) == 76 and all(d is None for d in again)
    # ... and through control-point interpolation.
    interpolated = plan.preprocess(interpolate=True, num_points=10)["BeamSequence"][0]
    assert interpolated["SourceToSurfaceDistances"] == [None] * 10
    assert len(interpolated["GantryAngles"]) == 10


def test_control_point_without_positions_inherits_the_previous_ones(dicom_filepath):
    """A control point may omit unchanged leaf/jaw positions (DICOM); they are carried over."""
    ds = _phantom_plan_dataset(dicom_filepath)
    del ds.BeamSequence[0].ControlPointSequence[1].BeamLimitingDevicePositionSequence

    control_points = _loaded(ds).beam_sequence[0].control_points

    assert len(control_points) == 76
    assert set(control_points[1].position_data) == {"MLCX", "ASYMX", "ASYMY"}
    for device in ("MLCX", "ASYMX", "ASYMY"):
        np.testing.assert_array_equal(
            control_points[1].position_data[device], control_points[0].position_data[device]
        )
    # The control point after it still reads its own (changed) MLC positions.
    assert not np.array_equal(
        control_points[2].position_data["MLCX"], control_points[0].position_data["MLCX"]
    )


def test_beam_whose_first_control_point_has_no_positions_is_rejected(dicom_filepath):
    ds = _phantom_plan_dataset(dicom_filepath)
    del ds.BeamSequence[0].ControlPointSequence[0].BeamLimitingDevicePositionSequence

    with pytest.raises(ValueError, match="first control point defines no"):
        _loaded(ds)


# --- Jaw types X/Y, non-integer energy, beam without MLCX ---------------------------


def _phantom_plan_with_symmetric_x_jaw(dicom_filepath):
    """The phantom plan with its ASYMX jaw relabelled as the symmetric jaw type ``X``."""
    ds = _phantom_plan_dataset(dicom_filepath)
    beam = ds.BeamSequence[0]
    for device in beam.BeamLimitingDeviceSequence:
        if device.RTBeamLimitingDeviceType == "ASYMX":
            device.RTBeamLimitingDeviceType = "X"
    for cp in beam.ControlPointSequence:
        for item in cp.BeamLimitingDevicePositionSequence:
            if item.RTBeamLimitingDeviceType == "ASYMX":
                item.RTBeamLimitingDeviceType = "X"
    return ds


def test_symmetric_jaw_positions_are_stored_flat_like_asymmetric_ones(dicom_filepath):
    info = _loaded(_phantom_plan_with_symmetric_x_jaw(dicom_filepath)).preprocess(interpolate=False)

    beam = info["BeamSequence"][0]
    assert beam["ASYMX"] is None
    assert np.asarray(beam["X"]).shape == (76, 2)
    assert np.asarray(beam["ASYMY"]).shape == (76, 2)
    assert beam["X"][0] == [-200.0, 200.0]


@pytest.mark.parametrize(("energy", "expected"), [(2.5, "2.5MV"), (10, "10MV"), (6.0, "6MV")])
def test_nominal_beam_energy_is_not_truncated(dicom_filepath, energy, expected):
    ds = _phantom_plan_dataset(dicom_filepath)
    ds.BeamSequence[0].ControlPointSequence[0].NominalBeamEnergy = energy

    info = _loaded(ds).preprocess(interpolate=False)

    assert info["BeamSequence"][0]["NominalBeamEnergy"] == expected


def test_treatment_beam_without_mlcx_is_rejected_with_a_clear_error(dicom_filepath):
    ds = _phantom_plan_dataset(dicom_filepath)
    beam = ds.BeamSequence[0]
    beam.BeamLimitingDeviceSequence = [
        d for d in beam.BeamLimitingDeviceSequence if d.RTBeamLimitingDeviceType != "MLCX"
    ]

    with pytest.raises(ValueError, match="has no MLCX"):
        _loaded(ds)


def test_get_jaw_image_works_on_a_control_point_loaded_from_dicom(dicom_filepath):
    """The jaw image is built from the Y jaw as the DICOM reader stores it (flat [y1, y2])."""
    control_point = (
        _loaded(_phantom_plan_dataset(dicom_filepath)).beam_sequence[0].control_points[0]
    )
    assert control_point.get_asym_y().shape == (2,)

    image = control_point.get_jaw_image()

    assert image.shape == (400, 400)  # 80 leaf pairs x 5 px, 400 px wide
    assert 0 < image.sum() < image.size  # the jaw opening covers part of the field, not all


# --- Cumulative meterset weights are normalised to the delivered fraction (0..1) ------


def _phantom_plan_with_final_weight(dicom_filepath, final_weight: float):
    """The phantom plan with its treatment beam's weights rescaled to end on ``final_weight``."""
    ds = _phantom_plan_dataset(dicom_filepath)
    beam = ds.BeamSequence[0]
    for cp in beam.ControlPointSequence:
        cp.CumulativeMetersetWeight = float(cp.CumulativeMetersetWeight) * final_weight
    beam.FinalCumulativeMetersetWeight = final_weight
    return ds


def _weights(plan: Plan, **preprocess_kwargs) -> list[float]:
    info = plan.preprocess(**preprocess_kwargs)
    return info["BeamSequence"][0]["CumulativeMetersetWeights"]


@pytest.mark.parametrize("final_weight", [390.0, 100.0])
def test_meterset_weights_are_normalised_whatever_the_source_scale(dicom_filepath, final_weight):
    reference = _weights(_loaded(_phantom_plan_dataset(dicom_filepath)), interpolate=False)
    rescaled = _loaded(_phantom_plan_with_final_weight(dicom_filepath, final_weight))

    weights = _weights(rescaled, interpolate=False)

    assert weights[0] == 0.0 and weights[-1] == 1.0
    np.testing.assert_allclose(weights, reference, rtol=0, atol=1e-12)
    # Normalising commutes with control-point interpolation (both are linear in the weight).
    np.testing.assert_allclose(
        _weights(rescaled, interpolate=True, num_points=40),
        _weights(_loaded(_phantom_plan_dataset(dicom_filepath)), interpolate=True, num_points=40),
        rtol=0,
        atol=1e-12,
    )


def test_meterset_weights_with_final_weight_one_are_left_bit_identical(dicom_filepath):
    ds = _phantom_plan_dataset(dicom_filepath)
    stated = [float(cp.CumulativeMetersetWeight) for cp in ds.BeamSequence[0].ControlPointSequence]

    assert _weights(_loaded(ds), interpolate=False) == stated


def test_missing_final_weight_falls_back_to_the_last_control_point(dicom_filepath):
    ds = _phantom_plan_with_final_weight(dicom_filepath, 390.0)
    del ds.BeamSequence[0].FinalCumulativeMetersetWeight

    weights = _weights(_loaded(ds), interpolate=False)

    assert weights[0] == 0.0 and weights[-1] == 1.0


def test_final_weight_disagreeing_with_the_last_control_point_is_rejected(dicom_filepath):
    ds = _phantom_plan_dataset(dicom_filepath)
    ds.BeamSequence[0].FinalCumulativeMetersetWeight = 2.0  # last control point says 1

    with pytest.raises(ValueError, match="requires them to be equal"):
        _loaded(ds)


def test_zero_final_weight_is_left_as_stated(dicom_filepath):
    ds = _phantom_plan_dataset(dicom_filepath)
    beam = ds.BeamSequence[0]
    for cp in beam.ControlPointSequence:
        cp.CumulativeMetersetWeight = 0.0
    beam.FinalCumulativeMetersetWeight = 0.0

    weights = _weights(_loaded(ds), interpolate=False)

    assert set(weights) == {0.0}


# --- Interpolation must not cut off part of the delivery --------------------------------
# The phantom's treatment beam is one arc, 210 -> 150 deg through 0 (300 deg, 76 CPs).


def test_pinned_window_narrower_than_the_arc_raises(dicom_filepath):
    """Window 240 -> 120 lies inside the arc: sampling it would keep ~79 % of the MU only."""
    plan = _loaded(_phantom_plan_dataset(dicom_filepath))

    with pytest.raises(ValueError, match="does not contain the arc"):
        plan.preprocess(interpolate=True, spacing_deg=10.0, start_angle=240.0, stop_angle=120.0)


def test_pinned_window_containing_the_arc_keeps_weights_from_0_to_1(dicom_filepath):
    plan = _loaded(_phantom_plan_dataset(dicom_filepath))

    info = plan.preprocess(interpolate=True, spacing_deg=2.0, start_angle=181.0, stop_angle=179.0)

    beam = info["BeamSequence"][0]
    weights = beam["CumulativeMetersetWeights"]
    assert weights[0] == 0.0 and weights[-1] == pytest.approx(1.0)
    assert all(a <= b + 1e-12 for a, b in zip(weights, weights[1:], strict=False))
    assert beam["IsActive"][0] is False and beam["IsActive"][-1] is False  # padded both ends


def test_full_circle_window_is_never_refused(dicom_filepath):
    """A full circle contains every arc, also one that crosses the window's start angle."""
    plan = _loaded(_phantom_plan_dataset(dicom_filepath))

    info = plan.preprocess(interpolate=True, spacing_deg=10.0, start_angle=0.0, stop_angle=0.0)

    beam = info["BeamSequence"][0]
    active = [
        w for w, on in zip(beam["CumulativeMetersetWeights"], beam["IsActive"], strict=True) if on
    ]
    assert min(active) == 0.0 and max(active) == pytest.approx(1.0)  # nothing cut off


def test_explicit_angles_may_sample_part_of_the_arc(dicom_filepath):
    """An angle list is a sampling request, not a delivery: allowed here, refused on write."""
    plan = _loaded(_phantom_plan_dataset(dicom_filepath))

    weights = _weights(plan, interpolate=True, angles=[250.0, 300.0, 350.0])

    assert len(weights) == 3
    assert 0.0 < weights[0] < weights[-1] < 1.0


def test_full_circle_window_pads_in_window_order(dicom_filepath):
    """Window 180 -> 180: 180 deg is equally far from both arc ends (210 and 150).

    It is the frame's first and last position; the first lies before the arc (weight 0), the
    last after it (weight 1).
    """
    plan = _loaded(_phantom_plan_dataset(dicom_filepath))

    info = plan.preprocess(interpolate=True, spacing_deg=10.0, start_angle=180.0, stop_angle=180.0)

    beam = info["BeamSequence"][0]
    weights = beam["CumulativeMetersetWeights"]
    assert beam["GantryAngles"][0] == 180.0 and beam["GantryAngles"][-1] == 180.0
    assert beam["IsActive"][0] is False and beam["IsActive"][-1] is False
    assert weights[0] == 0.0 and weights[-1] == pytest.approx(1.0)
    assert all(a <= b + 1e-12 for a, b in zip(weights, weights[1:], strict=False))


# --- Couch angle: stored per beam; table geometry the model cannot hold is refused ---------


def _beam_info(dataset) -> dict:
    return _loaded(dataset).preprocess(interpolate=False)["BeamSequence"][0]


@pytest.mark.parametrize("on_every_control_point", [False, True])
def test_couch_angle_is_loaded_and_serialised(dicom_filepath, on_every_control_point):
    """15 deg on the first control point, or repeated unchanged on all of them."""
    ds = _phantom_plan_dataset(dicom_filepath)
    control_points = ds.BeamSequence[0].ControlPointSequence
    for cp in control_points if on_every_control_point else control_points[:1]:
        cp.PatientSupportAngle = 15.0

    beam = _beam_info(ds)

    assert beam["PatientSupportAngle"] == 15.0
    assert (
        Plan.from_json(plan_dict={"BeamSequence": [beam]})
        .beam_sequence[0]
        .beam_info["PatientSupportAngle"]
        == 15.0
    )  # survives the plan.json path


def test_couch_angle_not_stated_by_the_plan_is_not_invented(dicom_filepath):
    ds = _phantom_plan_dataset(dicom_filepath)
    for cp in ds.BeamSequence[0].ControlPointSequence:
        if "PatientSupportAngle" in cp:
            del cp.PatientSupportAngle

    assert _beam_info(ds)["PatientSupportAngle"] is None


def test_couch_angle_changing_within_a_beam_is_refused(dicom_filepath):
    ds = _phantom_plan_dataset(dicom_filepath)
    control_points = ds.BeamSequence[0].ControlPointSequence
    control_points[0].PatientSupportAngle = 10.0
    control_points[10].PatientSupportAngle = 20.0

    with pytest.raises(ValueError, match="PatientSupportAngle changes within the beam"):
        _loaded(ds)


def test_couch_angle_equal_across_the_360_wrap_is_one_angle(dicom_filepath):
    ds = _phantom_plan_dataset(dicom_filepath)
    control_points = ds.BeamSequence[0].ControlPointSequence
    control_points[0].PatientSupportAngle = 0.0
    control_points[10].PatientSupportAngle = 360.0

    assert _beam_info(ds)["PatientSupportAngle"] == 0.0


@pytest.mark.parametrize(
    "tag",
    ["TableTopPitchAngle", "TableTopRollAngle", "TableTopEccentricAngle", "GantryPitchAngle"],
)
def test_angles_the_model_cannot_hold_are_refused_when_not_zero(dicom_filepath, tag):
    ds = _phantom_plan_dataset(dicom_filepath)
    assert float(getattr(ds.BeamSequence[0].ControlPointSequence[0], tag)) == 0.0  # phantom: 0
    setattr(ds.BeamSequence[0].ControlPointSequence[0], tag, 2.5)

    with pytest.raises(ValueError, match=tag):
        _loaded(ds)


def test_an_unsupported_angle_is_refused_on_any_control_point(dicom_filepath):
    """Not only the first control point is looked at."""
    ds = _phantom_plan_dataset(dicom_filepath)
    ds.BeamSequence[0].ControlPointSequence[40].GantryPitchAngle = 1.0

    with pytest.raises(ValueError, match="GantryPitchAngle is 1 deg"):
        _loaded(ds)


# --- Beam energy: unit by radiation type; not stated is None -------------------------------


@pytest.mark.parametrize(
    ("radiation_type", "energy", "expected"),
    [
        ("PHOTON", 6, "6MV"),
        ("PHOTON", 2.5, "2.5MV"),
        ("ELECTRON", 9, "9MeV"),
        ("PROTON", 150, "150MeV"),
    ],
)
def test_beam_energy_unit_follows_the_radiation_type(
    dicom_filepath, radiation_type, energy, expected
):
    ds = _phantom_plan_dataset(dicom_filepath)
    ds.BeamSequence[0].RadiationType = radiation_type
    ds.BeamSequence[0].ControlPointSequence[0].NominalBeamEnergy = energy

    beam = _loaded(ds).preprocess(interpolate=False)["BeamSequence"][0]

    assert beam["NominalBeamEnergy"] == expected
    assert beam["RadiationType"] == radiation_type


def test_beam_energy_not_stated_is_none_not_a_placeholder(dicom_filepath):
    ds = _phantom_plan_dataset(dicom_filepath)
    for cp in ds.BeamSequence[0].ControlPointSequence:
        if "NominalBeamEnergy" in cp:
            del cp.NominalBeamEnergy

    beam = _loaded(ds).preprocess(interpolate=False)["BeamSequence"][0]

    assert beam["NominalBeamEnergy"] is None


# --- Leaf position boundaries: stored as stated, never derived ------------------------------


def _uneven_boundaries(leaf_pairs: int = 80) -> list[float]:
    """Boundaries of a leaf bank with 10 mm outer and 2.5 mm inner leaves (not evenly spaced)."""
    widths = [10.0] * 10 + [2.5] * (leaf_pairs - 20) + [10.0] * 10
    boundaries = [-sum(widths) / 2]
    for width in widths:
        boundaries.append(boundaries[-1] + width)
    return boundaries


def _mlcx_device(dataset):
    devices = dataset.BeamSequence[0].BeamLimitingDeviceSequence
    return next(d for d in devices if d.RTBeamLimitingDeviceType == "MLCX")


def test_leaf_boundaries_are_loaded_as_stated_and_survive_plan_json(dicom_filepath):
    ds = _phantom_plan_dataset(dicom_filepath)
    expected = _uneven_boundaries()
    _mlcx_device(ds).LeafPositionBoundaries = expected

    beam = _beam_info(ds)

    assert beam["LeafPositionBoundaries"] == {"MLCX": expected}
    reloaded = Plan.from_json(plan_dict=json.loads(json.dumps({"BeamSequence": [beam]})))
    assert reloaded.beam_sequence[0].beam_info["LeafPositionBoundaries"] == {"MLCX": expected}
    assert reloaded.preprocess(interpolate=False)["BeamSequence"][0]["LeafPositionBoundaries"] == {
        "MLCX": expected
    }


def test_phantom_leaf_boundaries_are_the_source_values(dicom_filepath):
    """80 leaf pairs of 5 mm from -200 to 200 mm, read from the plan (not generated)."""
    ds = _phantom_plan_dataset(dicom_filepath)

    stored = _beam_info(ds)["LeafPositionBoundaries"]

    assert list(stored) == ["MLCX"]  # the jaws have no leaf boundaries
    assert stored["MLCX"] == [float(v) for v in _mlcx_device(ds).LeafPositionBoundaries]
    assert len(stored["MLCX"]) == 81


@pytest.mark.parametrize("state", ["absent", "empty"])
def test_leaf_boundaries_not_stated_by_the_plan_are_not_invented(dicom_filepath, state):
    ds = _phantom_plan_dataset(dicom_filepath)
    if state == "absent":
        del _mlcx_device(ds).LeafPositionBoundaries
    else:
        _mlcx_device(ds).LeafPositionBoundaries = None

    assert _beam_info(ds)["LeafPositionBoundaries"] == {}


@pytest.mark.parametrize("count", [80, 82, 1])
def test_leaf_boundary_count_not_matching_the_leaf_pairs_is_refused(dicom_filepath, count):
    ds = _phantom_plan_dataset(dicom_filepath)
    _mlcx_device(ds).LeafPositionBoundaries = [float(i) for i in range(count)]

    with pytest.raises(ValueError, match=f"80 leaf pairs but {count} leaf position boundaries"):
        _loaded(ds)


def test_plan_json_from_before_the_boundaries_were_stored_loads_with_none(dicom_filepath):
    beam = _beam_info(_phantom_plan_dataset(dicom_filepath))
    del beam["LeafPositionBoundaries"]

    reloaded = Plan.from_json(plan_dict={"BeamSequence": [beam]})

    assert reloaded.beam_sequence[0].beam_info["LeafPositionBoundaries"] is None


# --- Machine name and fractions: as stated, or None - never a placeholder -------------------


def test_machine_name_is_loaded_as_stated(dicom_filepath):
    plan_info = _loaded(_phantom_plan_dataset(dicom_filepath)).preprocess(interpolate=False)

    assert plan_info["BeamSequence"][0]["TreatmentMachineName"] == "Versa_E"
    assert plan_info["MachineModel"] == "Versa_E"


@pytest.mark.parametrize("state", ["absent", "empty", "blank"])
def test_machine_name_not_stated_by_the_plan_is_none(dicom_filepath, state):
    """Also: the planning system's model name is not passed off as the treatment machine."""
    ds = _phantom_plan_dataset(dicom_filepath)
    ds.ManufacturerModelName = "SomePlanningSystem"
    if state == "absent":
        del ds.BeamSequence[0].TreatmentMachineName
    else:
        ds.BeamSequence[0].TreatmentMachineName = "" if state == "empty" else "  "

    plan_info = _loaded(ds).preprocess(interpolate=False)

    assert plan_info["BeamSequence"][0]["TreatmentMachineName"] is None
    assert plan_info["MachineModel"] is None


@pytest.mark.parametrize("state", ["absent", "empty"])
def test_fractions_not_stated_by_the_plan_are_none(dicom_filepath, state):
    ds = _phantom_plan_dataset(dicom_filepath)
    if state == "absent":
        del ds.FractionGroupSequence[0].NumberOfFractionsPlanned
    else:
        ds.FractionGroupSequence[0].NumberOfFractionsPlanned = None

    assert _loaded(ds).preprocess(interpolate=False)["Fractions"] is None


def test_fractions_are_loaded_as_stated(dicom_filepath):
    plan_info = _loaded(_phantom_plan_dataset(dicom_filepath)).preprocess(interpolate=False)

    assert plan_info["Fractions"] == 20.0


# --- Beam name and dosimeter unit: stored as stated -----------------------------------------


def test_phantom_beam_name_and_dosimeter_unit_are_loaded_and_survive_plan_json(dicom_filepath):
    beam = _beam_info(_phantom_plan_dataset(dicom_filepath))

    assert beam["BeamName"] == "1"
    assert beam["PrimaryDosimeterUnit"] == "MU"
    reloaded = Plan.from_json(plan_dict=json.loads(json.dumps({"BeamSequence": [beam]})))
    assert reloaded.beam_sequence[0].beam_info["BeamName"] == "1"
    assert reloaded.beam_sequence[0].beam_info["PrimaryDosimeterUnit"] == "MU"


def test_beam_name_and_dosimeter_unit_are_stored_as_stated(dicom_filepath):
    ds = _phantom_plan_dataset(dicom_filepath)
    ds.BeamSequence[0].BeamName = "Arc CW 181-179"
    ds.BeamSequence[0].PrimaryDosimeterUnit = "MINUTE"

    beam = _beam_info(ds)

    assert beam["BeamName"] == "Arc CW 181-179"
    assert beam["PrimaryDosimeterUnit"] == "MINUTE"  # not assumed to be MU


@pytest.mark.parametrize("keyword", ["BeamName", "PrimaryDosimeterUnit"])
@pytest.mark.parametrize("state", ["absent", "empty", "blank"])
def test_beam_name_or_dosimeter_unit_not_stated_is_none(dicom_filepath, keyword, state):
    ds = _phantom_plan_dataset(dicom_filepath)
    if state == "absent":
        delattr(ds.BeamSequence[0], keyword)
    else:
        setattr(ds.BeamSequence[0], keyword, "" if state == "empty" else "  ")

    assert _beam_info(ds)[keyword] is None


def test_plan_json_from_before_name_and_unit_were_stored_loads_with_none(dicom_filepath):
    beam = _beam_info(_phantom_plan_dataset(dicom_filepath))
    del beam["BeamName"]
    del beam["PrimaryDosimeterUnit"]

    reloaded = Plan.from_json(plan_dict={"BeamSequence": [beam]})

    assert reloaded.beam_sequence[0].beam_info["BeamName"] is None
    assert reloaded.beam_sequence[0].beam_info["PrimaryDosimeterUnit"] is None


# --- Wedges, compensators, bolus, blocks: dropped on load, with a warning -------------------

_BEAM_LOGGER = "pyconvert.handlers.plan.beam"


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


def _accessory_warnings(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == _BEAM_LOGGER and "The plan model does not hold these" in r.getMessage()
    ]


@pytest.mark.parametrize("accessory", ["wedge", "compensator", "bolus", "block"])
def test_beam_with_an_accessory_loads_without_it_and_says_so(dicom_filepath, accessory, caplog):
    plain = _beam_info(_phantom_plan_dataset(dicom_filepath))
    ds = _with_accessory(_phantom_plan_dataset(dicom_filepath), accessory)

    with caplog.at_level(logging.WARNING, logger=_BEAM_LOGGER):
        beam = _beam_info(ds)

    assert beam == plain  # the plan data is that of the beam without the accessory
    warnings = _accessory_warnings(caplog)
    assert len(warnings) == 1
    assert f"Beam 1 carries 1 x {accessory}." in warnings[0]
    assert "written back WITHOUT them" in warnings[0]


def test_beam_with_several_accessories_names_them_in_one_warning(dicom_filepath, caplog):
    ds = _with_accessory(_with_accessory(_phantom_plan_dataset(dicom_filepath), "wedge"), "bolus")

    with caplog.at_level(logging.WARNING, logger=_BEAM_LOGGER):
        _loaded(ds)

    warnings = _accessory_warnings(caplog)
    assert len(warnings) == 1
    assert "Beam 1 carries 1 x wedge, 1 x bolus." in warnings[0]


def test_beam_without_accessories_loads_without_that_warning(dicom_filepath, caplog):
    with caplog.at_level(logging.WARNING, logger=_BEAM_LOGGER):
        _loaded(_phantom_plan_dataset(dicom_filepath))

    assert _accessory_warnings(caplog) == []


def test_accessory_is_reported_when_its_count_and_its_list_disagree(dicom_filepath, caplog):
    """A wedge listed under a count of 0, and two blocks counted but not listed."""
    ds = _with_accessory(_phantom_plan_dataset(dicom_filepath), "wedge")
    ds.BeamSequence[0].NumberOfWedges = 0
    ds.BeamSequence[0].NumberOfBlocks = 2

    with caplog.at_level(logging.WARNING, logger=_BEAM_LOGGER):
        _loaded(ds)

    assert "Beam 1 carries 1 x wedge, 2 x block." in _accessory_warnings(caplog)[0]


# --- Fluence mode (e.g. flattening-filter-free): stored as stated --------------------------


def _with_fluence_mode(dataset, mode, mode_id=None):
    """Set the first beam's fluence mode (``mode=None`` removes the sequence), in place."""
    beam = dataset.BeamSequence[0]
    if mode is None:
        if "PrimaryFluenceModeSequence" in beam:
            del beam.PrimaryFluenceModeSequence
        return dataset
    item = pydicom.Dataset()
    item.FluenceMode = mode
    if mode_id is not None:
        item.FluenceModeID = mode_id
    beam.PrimaryFluenceModeSequence = [item]
    return dataset


def test_phantom_fluence_mode_is_loaded_and_survives_plan_json(dicom_filepath):
    beam = _beam_info(_phantom_plan_dataset(dicom_filepath))

    assert beam["FluenceMode"] == "STANDARD"
    assert beam["FluenceModeID"] is None
    reloaded = Plan.from_json(plan_dict=json.loads(json.dumps({"BeamSequence": [beam]})))
    assert reloaded.beam_sequence[0].beam_info["FluenceMode"] == "STANDARD"
    assert reloaded.beam_sequence[0].beam_info["FluenceModeID"] is None


def test_flattening_filter_free_beam_is_told_apart_from_a_flattened_one(dicom_filepath):
    """Same nominal energy, different beam: the stored plan data says which."""
    flattened = _beam_info(_phantom_plan_dataset(dicom_filepath))
    fff = _beam_info(
        _with_fluence_mode(_phantom_plan_dataset(dicom_filepath), "NON_STANDARD", "FFF")
    )

    assert fff["NominalBeamEnergy"] == flattened["NominalBeamEnergy"] == "10MV"
    assert (fff["FluenceMode"], fff["FluenceModeID"]) == ("NON_STANDARD", "FFF")
    assert (flattened["FluenceMode"], flattened["FluenceModeID"]) == ("STANDARD", None)
    reloaded = Plan.from_json(plan_dict=json.loads(json.dumps({"BeamSequence": [fff]})))
    assert reloaded.beam_sequence[0].beam_info["FluenceModeID"] == "FFF"


@pytest.mark.parametrize("state", ["absent", "empty"])
def test_fluence_mode_not_stated_by_the_plan_is_none_not_standard(dicom_filepath, state):
    ds = _with_fluence_mode(_phantom_plan_dataset(dicom_filepath), None)
    if state == "empty":
        ds.BeamSequence[0].PrimaryFluenceModeSequence = []

    beam = _beam_info(ds)

    assert beam["FluenceMode"] is None
    assert beam["FluenceModeID"] is None


def test_two_fluence_modes_on_one_beam_are_refused(dicom_filepath):
    ds = _with_fluence_mode(_phantom_plan_dataset(dicom_filepath), "STANDARD")
    beam = ds.BeamSequence[0]
    beam.PrimaryFluenceModeSequence = [*beam.PrimaryFluenceModeSequence, pydicom.Dataset()]

    with pytest.raises(ValueError, match="PrimaryFluenceModeSequence holds 2 items"):
        _loaded(ds)


def test_non_standard_fluence_mode_without_an_id_is_stored_as_stated_with_a_warning(
    dicom_filepath, caplog
):
    ds = _with_fluence_mode(_phantom_plan_dataset(dicom_filepath), "NON_STANDARD")

    with caplog.at_level(logging.WARNING, logger=_BEAM_LOGGER):
        beam = _beam_info(ds)

    assert (beam["FluenceMode"], beam["FluenceModeID"]) == ("NON_STANDARD", None)
    messages = [r.getMessage() for r in caplog.records if r.name == _BEAM_LOGGER]
    assert sum("NON_STANDARD fluence mode without a FluenceModeID" in m for m in messages) == 1


def test_plan_json_from_before_the_fluence_mode_was_stored_loads_with_none(dicom_filepath):
    beam = _beam_info(_phantom_plan_dataset(dicom_filepath))
    del beam["FluenceMode"]
    del beam["FluenceModeID"]

    reloaded = Plan.from_json(plan_dict={"BeamSequence": [beam]})

    assert reloaded.beam_sequence[0].beam_info["FluenceMode"] is None
    assert reloaded.beam_sequence[0].beam_info["FluenceModeID"] is None


# --- Collimator angle: one per beam; a collimator turning during the beam is refused ---------


def _with_collimator_angles(dataset, angles: dict[int, float | None]):
    """Set ``BeamLimitingDeviceAngle`` per control point index (None removes it), in place."""
    control_points = dataset.BeamSequence[0].ControlPointSequence
    for index, angle in angles.items():
        if angle is None:
            if "BeamLimitingDeviceAngle" in control_points[index]:
                del control_points[index].BeamLimitingDeviceAngle
        else:
            control_points[index].BeamLimitingDeviceAngle = angle
    return dataset


def test_phantom_collimator_angle_is_loaded(dicom_filepath):
    """The phantom states 0 deg at the first control point only."""
    assert _beam_info(_phantom_plan_dataset(dicom_filepath))["BeamLimitingDeviceAngle"] == 0.0


@pytest.mark.parametrize("angle", [30.0, 0.0, 345.5])
def test_collimator_angle_repeated_unchanged_on_every_control_point_loads(dicom_filepath, angle):
    ds = _phantom_plan_dataset(dicom_filepath)
    count = len(ds.BeamSequence[0].ControlPointSequence)
    _with_collimator_angles(ds, dict.fromkeys(range(count), angle))

    assert _beam_info(ds)["BeamLimitingDeviceAngle"] == angle


@pytest.mark.parametrize(("first", "later"), [(0.0, 360.0), (360.0, 0.0), (0.0, 359.9999999995)])
def test_the_same_collimator_angle_written_differently_loads(dicom_filepath, first, later):
    ds = _with_collimator_angles(_phantom_plan_dataset(dicom_filepath), {0: first, 40: later})

    assert _beam_info(ds)["BeamLimitingDeviceAngle"] == first


@pytest.mark.parametrize(("index", "later"), [(1, 30.0), (40, 0.5), (75, 90.0)])
def test_collimator_angle_changing_within_a_beam_is_refused(dicom_filepath, index, later):
    """A collimator angle that changes within a beam raises instead of being stored as static."""
    ds = _with_collimator_angles(_phantom_plan_dataset(dicom_filepath), {0: 0.0, index: later})

    with pytest.raises(ValueError, match="BeamLimitingDeviceAngle changes within the beam") as e:
        _loaded(ds)
    assert f"0 deg at control point 0, {later:g} deg at control point {index}" in str(e.value)


def test_later_control_points_that_do_not_repeat_the_angle_or_state_it_empty_load(dicom_filepath):
    """DICOM requires the angle at the first control point and where it changes only."""
    ds = _with_collimator_angles(_phantom_plan_dataset(dicom_filepath), {0: 15.0, 5: None})
    ds.BeamSequence[0].ControlPointSequence[6].BeamLimitingDeviceAngle = None

    assert _beam_info(ds)["BeamLimitingDeviceAngle"] == 15.0
