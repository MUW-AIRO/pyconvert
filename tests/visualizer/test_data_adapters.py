import json
import logging

import nibabel as nib
import numpy as np

from pyconvert.visualizer.data_adapters import VisualizerDataAdapter


def _write_nifti(path, arr):
    aff = np.eye(4, dtype=np.float32)
    img = nib.Nifti1Image(arr.astype(np.float32), aff)
    nib.save(img, str(path))


def test_from_processed_directory_loads_ct_masks_dose_and_plan(tmp_path):
    ct = np.random.randn(16, 16, 8).astype(np.float32)
    dose = np.abs(np.random.randn(16, 16, 8).astype(np.float32))
    mask = np.zeros((16, 16, 8), dtype=np.uint8)
    mask[3:8, 4:10, 2:5] = 1

    _write_nifti(tmp_path / "CT.nii.gz", ct)
    _write_nifti(tmp_path / "Dose_0.nii.gz", dose)
    _write_nifti(tmp_path / "mask_PTV.nii.gz", mask)

    plan = {
        "BeamSequence": [
            {
                "BeamNumber": 1,
                "BeamMeterset": 200.0,
                "GantryRotationDirection": "CW",
                "NominalBeamEnergy": "6MV",
                "GantryAngles": [0.0, 2.0],
                "CumulativeMetersetWeights": [0.0, 1.0],
                "MLCX": [
                    [[-10.0, 10.0], [-10.0, 10.0]],
                    [[-8.0, 8.0], [-8.0, 8.0]],
                ],
                "ASYMY": [[-20.0, 20.0], [-20.0, 20.0]],
                "IsActive": [True, True],
            }
        ]
    }
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")

    bundle = VisualizerDataAdapter.from_processed_directory(tmp_path)

    assert bundle.ct.data.shape == (16, 16, 8)
    assert "PTV" in bundle.masks
    assert bundle.dose is not None
    assert bundle.plan is not None
    assert len(bundle.plan.beams) == 1
    assert len(bundle.plan.beams[0].control_points) == 2


def test_from_processed_directory_pairs_multiple_doses_with_plans(tmp_path):
    ct = np.random.randn(12, 12, 6).astype(np.float32)
    _write_nifti(tmp_path / "CT.nii.gz", ct)
    _write_nifti(
        tmp_path / "Dose_0_PLAN_A.nii.gz", np.abs(np.random.randn(12, 12, 6)).astype(np.float32)
    )
    _write_nifti(
        tmp_path / "Dose_0_PLAN_B.nii.gz", np.abs(np.random.randn(12, 12, 6)).astype(np.float32)
    )

    plan_a = {
        "BeamSequence": [
            {
                "BeamNumber": 1,
                "BeamMeterset": 100.0,
                "GantryRotationDirection": "CW",
                "NominalBeamEnergy": "6MV",
                "GantryAngles": [0.0, 2.0],
                "CumulativeMetersetWeights": [0.0, 1.0],
                "MLCX": [[[-10.0, 10.0]], [[-8.0, 8.0]]],
                "ASYMY": [[-20.0, 20.0], [-20.0, 20.0]],
                "IsActive": [True, True],
            }
        ]
    }
    plan_b = {
        "BeamSequence": [
            {
                "BeamNumber": 2,
                "BeamMeterset": 120.0,
                "GantryRotationDirection": "CW",
                "NominalBeamEnergy": "10MV",
                "GantryAngles": [5.0, 7.0],
                "CumulativeMetersetWeights": [0.0, 1.0],
                "MLCX": [[[-11.0, 11.0]], [[-9.0, 9.0]]],
                "ASYMY": [[-18.0, 18.0], [-18.0, 18.0]],
                "IsActive": [True, True],
            }
        ]
    }

    (tmp_path / "plan_PLAN_A.json").write_text(json.dumps(plan_a), encoding="utf-8")
    (tmp_path / "plan_PLAN_B.json").write_text(json.dumps(plan_b), encoding="utf-8")

    bundle = VisualizerDataAdapter.from_processed_directory(tmp_path)

    assert len(bundle.selections) == 2
    assert bundle.selections[0].dose is not None
    assert bundle.selections[0].plan is not None
    assert bundle.selections[1].dose is not None
    assert bundle.selections[1].plan is not None


def test_plan_beam_without_a_stated_energy_is_shown_as_unknown():
    """plan.json holds null for an energy the plan does not state; the viewer says so."""
    from pyconvert.visualizer.data_adapters import _build_plan_from_beam_sequence

    def beam(energy):
        return {
            "BeamNumber": 1,
            "BeamMeterset": 200.0,
            "GantryRotationDirection": "CW",
            "NominalBeamEnergy": energy,
            "GantryAngles": [0.0, 2.0],
            "CumulativeMetersetWeights": [0.0, 1.0],
            "MLCX": [[[-10.0, 10.0], [-10.0, 10.0]], [[-8.0, 8.0], [-8.0, 8.0]]],
            "ASYMY": [[-20.0, 20.0], [-20.0, 20.0]],
            "IsActive": [True, True],
        }

    timeline = _build_plan_from_beam_sequence([beam(None), beam("9MeV")])

    assert timeline is not None
    assert [b.nominal_energy for b in timeline.beams] == ["Unknown", "9MeV"]


def _viewer_beam(number: int, boundaries) -> dict:
    beam = {
        "BeamNumber": number,
        "BeamMeterset": 200.0,
        "GantryRotationDirection": "CW",
        "NominalBeamEnergy": "6MV",
        "GantryAngles": [0.0, 2.0],
        "CumulativeMetersetWeights": [0.0, 1.0],
        "MLCX": [[[-10.0, 10.0], [-10.0, 10.0]], [[-8.0, 8.0], [-8.0, 8.0]]],
        "ASYMY": [[-20.0, 20.0], [-20.0, 20.0]],
        "IsActive": [True, True],
    }
    if boundaries is not ...:
        beam["LeafPositionBoundaries"] = boundaries
    return beam


def test_plan_beam_carries_its_leaf_boundaries_to_the_viewer(caplog):
    from pyconvert.visualizer.data_adapters import _build_plan_from_beam_sequence

    with caplog.at_level(logging.WARNING, logger="pyconvert.visualizer.data_adapters"):
        timeline = _build_plan_from_beam_sequence([_viewer_beam(1, {"MLCX": [-10.0, 0.0, 30.0]})])

    assert timeline is not None
    assert timeline.beams[0].leaf_boundaries_mm.tolist() == [-10.0, 0.0, 30.0]
    assert caplog.records == []


def test_plan_beams_without_leaf_boundaries_are_named_in_one_warning(caplog):
    """``...`` = key absent (older plan.json), None, and a plan that states none for MLCX."""
    from pyconvert.visualizer.data_adapters import _build_plan_from_beam_sequence

    beams = [
        _viewer_beam(1, ...),
        _viewer_beam(2, None),
        _viewer_beam(3, {}),
        _viewer_beam(4, {"MLCX": [-10.0, 0.0, 30.0]}),
    ]

    with caplog.at_level(logging.WARNING, logger="pyconvert.visualizer.data_adapters"):
        timeline = _build_plan_from_beam_sequence(beams)

    assert timeline is not None
    assert [b.leaf_boundaries_mm is None for b in timeline.beams] == [True, True, True, False]
    assert len(caplog.records) == 1
    assert "Beam(s) 1, 2, 3: the plan data holds no leaf position boundaries" in (
        caplog.records[0].getMessage()
    )


def test_leaf_boundaries_that_do_not_fit_the_beam_are_reported_and_not_passed_on(caplog):
    """Two leaf pairs need three boundaries; the view must not draw from a contradiction."""
    from pyconvert.visualizer.data_adapters import _build_plan_from_beam_sequence

    with caplog.at_level(logging.WARNING, logger="pyconvert.visualizer.data_adapters"):
        timeline = _build_plan_from_beam_sequence([_viewer_beam(7, {"MLCX": [-10.0, 30.0]})])

    assert timeline is not None
    assert timeline.beams[0].leaf_boundaries_mm is None
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "Beam 7: its stored leaf position boundaries cannot be used" in message
        and "2 leaf pairs need 3 leaf position boundaries, got 2" in message
        for message in messages
    )


def _beam_with_jaws(**jaws) -> dict:
    """A two-leaf, two-control-point beam holding all six device keys, as the plan data does."""
    beam = {
        "BeamNumber": 1,
        "BeamMeterset": 200.0,
        "GantryRotationDirection": "CW",
        "NominalBeamEnergy": "6MV",
        "GantryAngles": [0.0, 2.0],
        "CumulativeMetersetWeights": [0.0, 1.0],
        "MLCX": [[[-10.0, 10.0], [-10.0, 10.0]], [[-8.0, 8.0], [-8.0, 8.0]]],
        "MLCY": None,
        "ASYMX": None,
        "ASYMY": None,
        "X": None,
        "Y": None,
        "IsActive": [True, True],
        "LeafPositionBoundaries": {"MLCX": [-5.0, 0.0, 5.0]},
    }
    beam.update(jaws)
    return beam


def test_y_jaws_are_read_whichever_key_the_plan_stores_them_under():
    """Symmetric Y jaws (key ``Y``) are read the same as asymmetric ones (``ASYMY``)."""
    from pyconvert.visualizer.data_adapters import _build_plan_from_beam_sequence

    series = [[-20.0, 20.0], [-15.0, 25.0]]
    for key in ("ASYMY", "Y"):
        timeline = _build_plan_from_beam_sequence([_beam_with_jaws(**{key: series})])

        assert timeline is not None
        control_points = timeline.beams[0].control_points
        assert [cp.asymy_mm.tolist() for cp in control_points] == series
        assert [cp.asymx_mm for cp in control_points] == [None, None]


def test_beam_without_y_jaws_loads_with_an_empty_jaw_pair():
    from pyconvert.visualizer.data_adapters import _build_plan_from_beam_sequence

    timeline = _build_plan_from_beam_sequence([_beam_with_jaws()])

    assert timeline is not None
    control_points = timeline.beams[0].control_points
    assert len(control_points) == 2  # the missing jaws do not drop the control points
    assert all(cp.asymy_mm.size == 0 for cp in control_points)


def test_x_jaws_reach_the_viewer_under_either_key_and_in_either_nesting():
    """``[[a, b]]`` is how plan.json files from before the jaws were stored flat hold a pair."""
    from pyconvert.visualizer.data_adapters import _build_plan_from_beam_sequence

    for key, series in (
        ("ASYMX", [[-30.0, 40.0], [-25.0, 45.0]]),
        ("X", [[[-30.0, 40.0]], [[-25.0, 45.0]]]),
    ):
        timeline = _build_plan_from_beam_sequence(
            [_beam_with_jaws(ASYMY=[[-20.0, 20.0], [-20.0, 20.0]], **{key: series})]
        )

        assert timeline is not None
        assert [cp.asymx_mm.tolist() for cp in timeline.beams[0].control_points] == [
            [-30.0, 40.0],
            [-25.0, 45.0],
        ]


def test_control_point_positions_of_a_device_the_beam_lacks_are_none():
    from types import SimpleNamespace

    from pyconvert.visualizer.data_adapters import _control_point_positions

    cps = [
        SimpleNamespace(
            position_data={"MLCX": np.array([[-1.0, 1.0]]), "Y": np.array([-5.0, 5.0])}
        ),
        SimpleNamespace(
            position_data={"MLCX": np.array([[-2.0, 2.0]]), "Y": np.array([-6.0, 6.0])}
        ),
    ]

    assert _control_point_positions(cps, "Y") == [[-5.0, 5.0], [-6.0, 6.0]]
    assert _control_point_positions(cps, "MLCX") == [[[-1.0, 1.0]], [[-2.0, 2.0]]]
    assert _control_point_positions(cps, "ASYMY") is None
    assert _control_point_positions([], "Y") is None


def test_couch_angle_and_patient_position_reach_the_viewer_as_stated():
    from pyconvert.visualizer.data_adapters import _build_plan_from_beam_sequence

    beam = _beam_with_jaws(
        ASYMY=[[-20.0, 20.0], [-20.0, 20.0]], PatientSupportAngle=15.0, PatientPosition="HFP"
    )

    timeline = _build_plan_from_beam_sequence([beam])

    assert timeline is not None
    assert timeline.beams[0].patient_support_angle_deg == 15.0
    assert timeline.beams[0].patient_position == "HFP"


def test_couch_angle_and_patient_position_not_stated_reach_the_viewer_as_none():
    """Key absent (older plan.json), null, and the placeholder text older files hold."""
    from pyconvert.visualizer.data_adapters import _build_plan_from_beam_sequence

    y_jaws = [[-20.0, 20.0], [-20.0, 20.0]]
    beams = [
        _beam_with_jaws(ASYMY=y_jaws),
        _beam_with_jaws(ASYMY=y_jaws, PatientSupportAngle=None, PatientPosition=None),
        _beam_with_jaws(ASYMY=y_jaws, PatientSupportAngle=0.0, PatientPosition="Unknown"),
    ]

    timeline = _build_plan_from_beam_sequence(beams)

    assert timeline is not None
    assert [b.patient_support_angle_deg for b in timeline.beams] == [None, None, 0.0]
    assert [b.patient_position for b in timeline.beams] == [None, None, None]
