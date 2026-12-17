from pathlib import Path

from pyconvert.handlers.plan.plan_handler import Plan


def _strip_uid_fields(plan_dict: dict) -> dict:
    return {k: v for k, v in plan_dict.items() if not k.startswith("_")}


def test_plan_dicom_roundtrip_via_json(dicom_filepath, preprocessing_config_path, tmp_path):
    case_dir = Path(dicom_filepath) / "MrAlderson/Case1"
    plans = Plan.from_dicom(case_dir)
    assert plans, "Expected at least one plan in DICOM dataset"

    plan = plans[0]
    processed = plan.preprocess(config_path=preprocessing_config_path, interpolate=False)
    plan.save_json(tmp_path)

    reloaded = Plan.from_json(tmp_path / "plan.json")

    processed_no_uid = _strip_uid_fields(processed)
    reloaded_no_uid = _strip_uid_fields(reloaded.plan_info)

    assert reloaded_no_uid["PlanLabel"] == processed_no_uid["PlanLabel"]
    assert reloaded_no_uid["PatientID"] == processed_no_uid["PatientID"]
    assert len(reloaded.beam_sequence) == len(processed_no_uid["BeamSequence"])

    if reloaded.beam_sequence:
        original_beam = processed_no_uid["BeamSequence"][0]
        reloaded_beam = reloaded.beam_sequence[0]
        assert len(reloaded_beam.control_points) == len(original_beam["GantryAngles"])
        assert reloaded_beam.control_points[0].gantry_angle == original_beam["GantryAngles"][0]
