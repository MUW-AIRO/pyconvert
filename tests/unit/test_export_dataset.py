"""Unit tests for the release export script (``example_scripts/export_dataset.py``).

Covers the rules that keep an exported dataset consistent: a full export never writes into
existing data, a case folder exists only when the case is complete, and a resumed export is
refused when it cannot be shown to use the pyconvert code of the earlier run. The pyconvert
loading itself is stubbed.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CLEAN = {"pyconvert_version": "1.0", "git_commit": "abc", "git_dirty": False}


@pytest.fixture
def export(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The export script as a module, reporting a fixed clean code identity."""
    spec = importlib.util.spec_from_file_location(
        "export_dataset_under_test", REPO_ROOT / "example_scripts" / "export_dataset.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "pyconvert_identity", lambda: dict(CLEAN))
    return module


class _Handler:
    """Stands in for a pyconvert handler: writes one file, or fails."""

    def __init__(self, file_name: str, fail: bool = False) -> None:
        self.file_name = file_name
        self.fail = fail

    def save_nifti(self, folder: Path, save_uids: bool) -> None:
        if self.fail:
            raise OSError("disk full")
        (folder / self.file_name).write_text("data", encoding="utf-8")


class _Case:
    """Stands in for ``pyconvert.case.Case``: two handlers, the second optionally failing."""

    fail_second = False

    def __init__(self) -> None:
        self.modality_handlers = {
            "CT": {"a": _Handler("CT.nii.gz")},
            "RTDOSE": {"b": _Handler("Dose_0.nii.gz", fail=type(self).fail_second)},
        }

    @classmethod
    def from_dicom(cls, **_kwargs: object) -> _Case:
        return cls()

    def get_handlers(self, _modality: object) -> list:
        return []


@pytest.fixture
def stub_case(export: ModuleType, monkeypatch: pytest.MonkeyPatch) -> type[_Case]:
    monkeypatch.setattr(_Case, "fail_second", False)
    monkeypatch.setattr(export, "Case", _Case)
    return _Case


def _cohort(root: Path, *case_names: str) -> Path:
    """A cohort whose case folders each hold one file with the DICOM magic."""
    for name in case_names:
        folder = root / "Patient" / name
        folder.mkdir(parents=True)
        (folder / "x.dcm").write_bytes(b"\0" * 128 + b"DICM")
    return root


def _write_run_file(export: ModuleType, folder: Path, **identity: object) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    run = {"started_utc": "2026-01-01T00:00:00+00:00", "only_missing": False, **CLEAN, **identity}
    (folder / export.RUN_FILE).write_text(json.dumps({"runs": [run]}), encoding="utf-8")


# --- A case folder exists only for a complete case --------------------------------------


def test_failed_case_leaves_neither_a_case_folder_nor_a_partial_one(export, stub_case, tmp_path):
    stub_case.fail_second = True
    out = tmp_path / "out" / "Case1"

    with pytest.raises(OSError, match="disk full"):
        export.export_case(tmp_path / "src", out)

    assert not out.exists()
    assert not out.with_name("Case1" + export.PARTIAL_SUFFIX).exists()
    assert export._export_or_error(tmp_path / "src", out) == "OSError: disk full"


def test_complete_case_replaces_a_leftover_partial_folder(export, stub_case, tmp_path):
    out = tmp_path / "out" / "Case1"
    partial = out.with_name("Case1" + export.PARTIAL_SUFFIX)
    partial.mkdir(parents=True)
    (partial / "stale_from_killed_run.nii.gz").write_text("half", encoding="utf-8")

    export.export_case(tmp_path / "src", out)

    assert sorted(f.name for f in out.iterdir()) == ["CT.nii.gz", "Dose_0.nii.gz"]
    assert not partial.exists()


def test_export_case_never_writes_into_an_existing_case_folder(export, stub_case, tmp_path):
    out = tmp_path / "out" / "Case1"
    out.mkdir(parents=True)

    with pytest.raises(FileExistsError):
        export.export_case(tmp_path / "src", out)

    assert list(out.iterdir()) == []


# --- A full export needs an empty folder; a resume needs the same code -------------------


def test_full_export_into_a_non_empty_folder_is_refused_and_writes_nothing(
    export, stub_case, tmp_path
):
    cohort = _cohort(tmp_path / "cohort", "Case1")
    out = tmp_path / "out"
    out.mkdir()
    (out / "something").write_text("x", encoding="utf-8")

    with pytest.raises(export.ExportRefusedError, match="not empty"):
        export.run(cohort, out)

    assert sorted(f.name for f in out.rglob("*")) == ["something"]


def test_full_export_writes_every_case_and_records_the_code(export, stub_case, tmp_path):
    cohort = _cohort(tmp_path / "cohort", "Case1", "Case2")
    out = tmp_path / "out"

    counts = export.run(cohort, out)

    assert counts == {"total": 2, "exported": 2, "skipped": 0, "failed": 0}
    assert (out / "Patient" / "Case 1" / "CT.nii.gz").is_file()
    runs = json.loads((out / export.RUN_FILE).read_text(encoding="utf-8"))["runs"]
    assert len(runs) == 1
    assert {k: runs[0][k] for k in CLEAN} == CLEAN and runs[0]["only_missing"] is False


def test_failed_case_is_counted_and_redone_by_only_missing(export, stub_case, tmp_path):
    cohort = _cohort(tmp_path / "cohort", "Case1")
    out = tmp_path / "out"
    stub_case.fail_second = True
    assert export.run(cohort, out) == {"total": 1, "exported": 0, "skipped": 0, "failed": 1}
    assert not (out / "Patient" / "Case 1").exists()

    stub_case.fail_second = False
    counts = export.run(cohort, out, only_missing=True)

    assert counts == {"total": 1, "exported": 1, "skipped": 0, "failed": 0}
    assert "[FAIL] Patient/Case1" in (out / export.LOG_FILE).read_text(encoding="utf-8")


def test_only_missing_skips_complete_cases_and_redoes_a_killed_one(export, stub_case, tmp_path):
    cohort = _cohort(tmp_path / "cohort", "Case1", "Case2")
    out = tmp_path / "out"
    _write_run_file(export, out)
    done = out / "Patient" / "Case 1"
    done.mkdir(parents=True)
    (done / "CT.nii.gz").write_text("from first run", encoding="utf-8")
    killed = out / "Patient" / ("Case 2" + export.PARTIAL_SUFFIX)
    killed.mkdir()
    (killed / "CT.nii.gz").write_text("half", encoding="utf-8")

    counts = export.run(cohort, out, only_missing=True)

    assert counts == {"total": 2, "exported": 1, "skipped": 1, "failed": 0}
    assert (done / "CT.nii.gz").read_text(encoding="utf-8") == "from first run"  # untouched
    assert sorted(f.name for f in (out / "Patient" / "Case 2").iterdir()) == [
        "CT.nii.gz",
        "Dose_0.nii.gz",
    ]
    assert not killed.exists()
    log = (out / export.LOG_FILE).read_text(encoding="utf-8")
    assert "[SKIP] Patient/Case1" in log and "[REDO] Patient/Case2" in log


@pytest.mark.parametrize(
    ("recorded", "reason"),
    [
        ({"git_commit": "other"}, "git_commit differs"),
        ({"pyconvert_version": "0.9"}, "pyconvert_version differs"),
        ({"git_dirty": True}, "uncommitted changes"),
    ],
)
def test_only_missing_is_refused_when_the_existing_data_comes_from_other_code(
    export, stub_case, tmp_path, recorded, reason
):
    cohort = _cohort(tmp_path / "cohort", "Case1")
    out = tmp_path / "out"
    _write_run_file(export, out, **recorded)

    with pytest.raises(export.ExportRefusedError, match=reason):
        export.run(cohort, out, only_missing=True)

    assert not (out / "Patient").exists()
    assert len(json.loads((out / export.RUN_FILE).read_text(encoding="utf-8"))["runs"]) == 1


def test_only_missing_is_refused_when_the_existing_data_has_no_run_file(
    export, stub_case, tmp_path
):
    cohort = _cohort(tmp_path / "cohort", "Case1")
    out = tmp_path / "out"
    (out / "Patient" / "Case0").mkdir(parents=True)

    with pytest.raises(export.ExportRefusedError, match="version of the existing data is unknown"):
        export.run(cohort, out, only_missing=True)


def test_allow_version_mix_continues_and_records_both_versions(export, stub_case, tmp_path):
    cohort = _cohort(tmp_path / "cohort", "Case1")
    out = tmp_path / "out"
    _write_run_file(export, out, git_commit="other")

    counts = export.run(cohort, out, only_missing=True, allow_version_mix=True)

    assert counts == {"total": 1, "exported": 1, "skipped": 0, "failed": 0}
    runs = json.loads((out / export.RUN_FILE).read_text(encoding="utf-8"))["runs"]
    assert [run["git_commit"] for run in runs] == ["other", "abc"]


def test_version_mix_reason_needs_a_known_identity(export):
    unknown = {"pyconvert_version": None, "git_commit": None, "git_dirty": None}

    assert export.version_mix_reason(dict(CLEAN), dict(CLEAN)) is None
    assert "can be determined" in export.version_mix_reason(unknown, unknown)


def test_command_line_reports_a_refusal_with_exit_code_2(export, stub_case, tmp_path, capsys):
    cohort = _cohort(tmp_path / "cohort", "Case1")
    out = tmp_path / "out"
    out.mkdir()
    (out / "something").write_text("x", encoding="utf-8")

    code = export.main(["--cohort-dir", str(cohort), "--output-dir", str(out)])

    assert code == 2
    assert "export refused" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        export.main(["--cohort-dir", str(cohort), "--output-dir", str(out), "--allow-version-mix"])


def test_release_paths_keep_the_patient_and_number_its_cases(export, tmp_path):
    """``<patient>/<case>/`` becomes ``<patient>/Case <n>``, numbered per patient in name order."""
    cases = [
        tmp_path / "P2" / "2021-05_boost",
        tmp_path / "P1" / "2020-03_prostate",
        tmp_path / "P1" / "2020-01_prostate",
    ]

    paths = export.release_case_paths(tmp_path, cases)

    assert paths == {
        tmp_path / "P1" / "2020-01_prostate": Path("P1", "Case 1"),
        tmp_path / "P1" / "2020-03_prostate": Path("P1", "Case 2"),
        tmp_path / "P2" / "2021-05_boost": Path("P2", "Case 1"),
    }


def test_release_paths_keep_every_parent_of_a_deeper_case(export, tmp_path):
    """For ``<site>/<patient>/<case>/`` every parent folder is kept."""
    case = tmp_path / "siteA" / "P1" / "2020-01_prostate"

    assert export.release_case_paths(tmp_path, [case]) == {case: Path("siteA", "P1", "Case 1")}


def test_release_paths_of_patient_folders_without_case_subfolder(export, tmp_path):
    """A case folder directly under the cohort is a patient: it keeps its name, as ``Case 1``."""
    cases = [tmp_path / "PatientB", tmp_path / "PatientA", tmp_path / "PatientC" / "case_x"]

    assert export.release_case_paths(tmp_path, cases) == {
        tmp_path / "PatientA": Path("PatientA", "Case 1"),
        tmp_path / "PatientB": Path("PatientB", "Case 1"),
        tmp_path / "PatientC" / "case_x": Path("PatientC", "Case 1"),
    }


def test_release_paths_when_the_cohort_folder_holds_the_files(export, tmp_path):
    """DICOM files directly in ``--cohort-dir``: the cohort folder's own name is the patient."""
    cohort = tmp_path / "PatientA"

    assert export.release_case_paths(cohort, [cohort]) == {cohort: Path("PatientA", "Case 1")}
