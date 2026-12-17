from pathlib import Path
from unittest.mock import MagicMock

import pytest

from pyconvert.preprocess import Preprocessor


def test_get_case_folders_excludes_hidden_entries(tmp_path):
    (tmp_path / "Patient" / "CaseA").mkdir(parents=True)
    (tmp_path / "Patient" / "CaseB").mkdir(parents=True)
    (tmp_path / "Patient" / ".hidden_case").mkdir(parents=True)
    (tmp_path / "readme.txt").write_text("not a directory", encoding="utf-8")

    preprocessor = Preprocessor(input_folder=tmp_path, source_format="dicom")
    case_names = [p.name for p in preprocessor.get_case_folders()]

    assert case_names == ["CaseA", "CaseB"]


def test_process_case_records_error_on_loader_failure(tmp_path, monkeypatch):
    input_root = tmp_path / "input"
    case_dir = input_root / "CaseWithError"
    input_root.mkdir()
    case_dir.mkdir()

    preprocessor = Preprocessor(input_folder=input_root, source_format="dicom")

    def _raise_loader_error(*args, **kwargs):
        raise RuntimeError("forced loader failure")

    monkeypatch.setattr("pyconvert.preprocess.Case.from_dicom", _raise_loader_error)

    success = preprocessor.process_case(
        case_folder=case_dir,
        output_folder=tmp_path / "output",
        save_format="numpy",
    )

    assert not success
    assert len(preprocessor.errors) == 1
    assert preprocessor.errors[0][0] == "CaseWithError"
    assert "forced loader failure" in preprocessor.errors[0][1]


def test_process_case_bad_modality_surfaces_boundary_error(tmp_path):
    """A bad modality is rejected by the real Case.from_dicom validator; process_case
    returns False and records the 'Unsupported modality' error."""
    input_root = tmp_path / "input"
    case_dir = input_root / "CaseBadModality"
    input_root.mkdir()
    case_dir.mkdir()

    preprocessor = Preprocessor(input_folder=input_root, source_format="dicom")

    success = preprocessor.process_case(
        case_folder=case_dir,
        output_folder=tmp_path / "output",
        modalities=["BOGUS"],
        save_format="numpy",
    )

    assert not success
    assert len(preprocessor.errors) == 1
    assert preprocessor.errors[0][0] == "CaseBadModality"
    assert "Unsupported modality" in preprocessor.errors[0][1]


def test_process_all_cases_returns_expected_summary(tmp_path, monkeypatch):
    input_root = tmp_path / "input"
    (input_root / "Patient" / "CaseSuccess").mkdir(parents=True)
    (input_root / "Patient" / "CaseFail").mkdir(parents=True)

    preprocessor = Preprocessor(input_folder=input_root, source_format="dicom")

    def _fake_process_case(case_folder: Path, **kwargs) -> bool:
        return case_folder.name == "CaseSuccess"

    monkeypatch.setattr(preprocessor, "process_case", _fake_process_case)

    summary = preprocessor.process_all_cases(
        output_folder=tmp_path / "output",
        save_format="numpy",
        skip_errors=True,
    )

    assert summary == {"successful": 1, "failed": 1, "total": 2}


def test_preprocessor_init_rejects_missing_input_dir(tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(ValueError, match="Input folder does not exist"):
        Preprocessor(input_folder=missing, source_format="dicom")


def test_preprocessor_init_rejects_invalid_source_format(tmp_path):
    with pytest.raises(ValueError, match="Invalid source_format"):
        Preprocessor(input_folder=tmp_path, source_format="invalid")


def test_preprocessor_accepts_str_and_enum_source_format(tmp_path):
    """Both a plain str and a SourceFormat member are accepted and normalised to the
    SourceFormat enum at construction."""
    from pyconvert.constants import SourceFormat

    p_str = Preprocessor(input_folder=tmp_path, source_format="nifti")
    assert p_str.source_format is SourceFormat.NIFTI

    p_enum = Preprocessor(input_folder=tmp_path, source_format=SourceFormat.DICOM)
    assert p_enum.source_format is SourceFormat.DICOM


def test_process_all_cases_returns_zero_summary_when_no_cases(tmp_path):
    preprocessor = Preprocessor(input_folder=tmp_path, source_format="dicom")

    summary = preprocessor.process_all_cases(output_folder=tmp_path / "out")

    assert summary == {"successful": 0, "failed": 0, "total": 0}


def test_process_all_cases_stops_on_first_error_when_skip_errors_false(tmp_path, monkeypatch):
    input_root = tmp_path / "input"
    patient_dir = input_root / "Patient1"
    patient_dir.mkdir(parents=True)
    (patient_dir / "Case1").mkdir()
    (patient_dir / "Case2").mkdir()

    preprocessor = Preprocessor(input_folder=input_root, source_format="dicom")

    calls = []

    def _fake_process_case(case_folder: Path, **kwargs) -> bool:
        calls.append(case_folder.name)
        return False

    monkeypatch.setattr(preprocessor, "process_case", _fake_process_case)

    summary = preprocessor.process_all_cases(
        output_folder=tmp_path / "out",
        save_format="numpy",
        skip_errors=False,
    )

    assert summary == {"successful": 0, "failed": 1, "total": 2}
    assert calls == ["Case1"]


def test_process_case_nifti_routes_to_case_from_nifti(tmp_path, monkeypatch):
    input_root = tmp_path / "input"
    case_dir = input_root / "CaseNifti"
    input_root.mkdir()
    case_dir.mkdir()

    preprocessor = Preprocessor(input_folder=input_root, source_format="nifti")

    fake_case = MagicMock()
    fake_case.preprocess_all.return_value = None
    fake_case.save_all_nifti.return_value = None

    from_nifti_calls = {"called": False}

    def _fake_from_nifti(*args, **kwargs):
        from_nifti_calls["called"] = True
        return fake_case

    monkeypatch.setattr("pyconvert.preprocess.Case.from_nifti", _fake_from_nifti)

    success = preprocessor.process_case(
        case_folder=case_dir,
        output_folder=tmp_path / "out",
        save_format="nifti",
        roi_config_path=tmp_path / "roi_config.json",
    )

    assert success
    assert from_nifti_calls["called"]


def _fake_case_worker(args):
    case_folder = args[3]
    return case_folder.name, True, None


def test_process_all_cases_parallel(tmp_path, monkeypatch):
    input_root = tmp_path / "input"
    patient_dir = input_root / "Patient1"
    patient_dir.mkdir(parents=True)
    (patient_dir / "Case1").mkdir()
    (patient_dir / "Case2").mkdir()

    preprocessor = Preprocessor(input_folder=input_root, source_format="dicom")

    monkeypatch.setattr("pyconvert.preprocess._process_case_worker", _fake_case_worker)

    summary = preprocessor.process_all_cases(
        output_folder=tmp_path / "out",
        num_workers=2,
    )

    assert summary == {"successful": 2, "failed": 0, "total": 2}
