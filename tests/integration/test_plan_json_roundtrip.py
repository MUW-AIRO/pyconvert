import json

import numpy as np

from pyconvert.handlers.plan.plan_handler import Plan


def test_plan_json_roundtrip_without_uids(monkeypatch, tmp_path):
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
            self.plan_type = "IMRT"
            self.beam_info = {"NumberOfControlPoints": 1}
            self.control_points = [_CP(0.0)]

    monkeypatch.setattr(
        "pyconvert.handlers.plan.plan_handler.load_config",
        lambda _path: {"NUM_POINTS": 3},
    )

    plan = Plan()
    plan.plan_info = {"PlanLabel": "P8", "PatientID": "ABC", "BeamSequence": []}
    plan.beam_sequence = [_Beam()]

    processed = plan.preprocess(config_path="config.json", interpolate=False)

    plan.save_json(tmp_path)

    saved = json.loads((tmp_path / "plan.json").read_text())
    assert saved["PlanLabel"] == "P8"
    assert len(saved["BeamSequence"]) == 1

    reloaded = Plan.from_json(tmp_path / "plan.json")
    assert reloaded.plan_info["PlanLabel"] == processed["PlanLabel"]
    assert len(reloaded.beam_sequence) == 1
    assert len(reloaded.beam_sequence[0].control_points) == 1
