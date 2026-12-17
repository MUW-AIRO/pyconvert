"""Smoke tests for the example scripts.

Runs the non-viewer, offline-capable ``example_scripts/*.py`` against the committed
MrAlderson phantom, so an example broken by an API change fails CI. Each script is run
via ``runpy.run_path(..., run_name="__main__")`` from the repo root, because the scripts
use repo-relative paths. Each test removes the script's expected outputs first, then
requires the run to complete and to write them non-empty.

The scripts write only under the gitignored ``tests/example_data/tmp/`` tree.
``export_dataset.py`` is tested in ``tests/unit/test_export_dataset.py``.
"""

import runpy
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = REPO_ROOT / "example_scripts"
TMP_DIR = REPO_ROOT / "tests" / "example_data" / "tmp"


def _run_example(script_name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Execute an example script's ``__main__`` block from the repo root.

    Args:
        script_name: File name of the script under ``example_scripts/``.
        monkeypatch: pytest fixture used to set (and auto-restore) the cwd to the
            repo root, so the scripts' repo-relative paths resolve.

    Raises:
        Exception: Whatever the script raises propagates and fails the test.
    """
    monkeypatch.chdir(REPO_ROOT)
    runpy.run_path(str(EXAMPLES_DIR / script_name), run_name="__main__")


def _assert_nonempty_file(path: Path) -> None:
    """Assert a path is an existing, non-empty file.

    Args:
        path: The output file expected to have been written by an example run.
    """
    assert path.is_file(), f"expected output file missing: {path}"
    assert path.stat().st_size > 0, f"expected output file is empty: {path}"


def test_example_handlers_writes_ct_dose_struct_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """example_handlers.py writes the CT/Dose/mask NIfTIs and the plan JSON.

    Cleans the expected outputs at the ``tmp/`` root first so their presence after
    the run shows this execution produced them.
    """
    expected_named = [
        TMP_DIR / "CT.nii.gz",
        TMP_DIR / "Dose_0.nii.gz",
        TMP_DIR / "plan.json",
    ]
    for stale in [*expected_named, *TMP_DIR.glob("mask_*.nii.gz")]:
        stale.unlink(missing_ok=True)

    _run_example("example_handlers.py", monkeypatch)

    for path in expected_named:
        _assert_nonempty_file(path)
    masks = list(TMP_DIR.glob("mask_*.nii.gz"))
    assert masks, "example_handlers wrote no structure masks"
    for mask in masks:
        _assert_nonempty_file(mask)


def test_preprocess_patient_single_dicom_writes_case_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    """preprocess_patient.py (default RUN_SINGLE_DICOM) writes the single-case dir.

    Removes the ``tmp/MrAlderson/Case1`` output directory first so the UID-suffixed
    files found afterwards are this run's output.
    """
    out_dir = TMP_DIR / "MrAlderson/Case1"
    if out_dir.exists():
        shutil.rmtree(out_dir)

    _run_example("preprocess_patient.py", monkeypatch)

    assert out_dir.is_dir(), f"single-case output dir missing: {out_dir}"
    cts = list(out_dir.glob("CT_*.nii.gz"))
    doses = list(out_dir.glob("Dose_*.nii.gz"))
    masks = list(out_dir.glob("mask_*.nii.gz"))
    plans = list(out_dir.glob("plan_*.json"))
    assert cts, "no CT NIfTI written"
    assert doses, "no Dose NIfTI written"
    assert masks, "no structure masks written"
    assert plans, "no plan JSON written"
    for path in [*cts, *doses, *masks, *plans]:
        _assert_nonempty_file(path)


def test_resample_dataset_resamples_a_released_case(monkeypatch: pytest.MonkeyPatch) -> None:
    """resample_dataset.py writes the phantom in the released format and resamples it.

    Sets ``sys.argv`` to just the script name so the script's argparse resolves to its
    offline defaults under ``runpy`` (which does not reset ``sys.argv``). Cleans the
    output dir first so the files found afterwards are this run's output. The released
    case keeps its native grids; every resampled NIfTI is on the 128^3 grid of
    ``config_small.json``.
    """
    import nibabel as nib

    work_dir = TMP_DIR / "resample_dataset"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    monkeypatch.setattr(sys, "argv", ["resample_dataset.py"])

    _run_example("resample_dataset.py", monkeypatch)

    released, resampled = work_dir / "released", work_dir / "resampled"
    for out_dir in (released, resampled):
        assert out_dir.is_dir(), f"output dir missing: {out_dir}"
        cts = list(out_dir.glob("CT.nii.gz"))  # released format: no UIDs in file names
        doses = list(out_dir.glob("Dose_*.nii.gz"))
        masks = list(out_dir.glob("mask_*.nii.gz"))
        plans = list(out_dir.glob("plan.json"))
        assert cts and doses and masks and plans, f"incomplete case in {out_dir}"
        for path in [*cts, *doses, *masks, *plans]:
            _assert_nonempty_file(path)
    assert nib.load(released / "CT.nii.gz").shape != (128, 128, 128)
    for path in resampled.glob("*.nii.gz"):
        assert nib.load(path).shape == (128, 128, 128), path.name


def test_full_circle_writes_reverse_dicom(monkeypatch: pytest.MonkeyPatch) -> None:
    """full_circle.py writes the reverse-path GeneAlderson DICOM case.

    Removes the whole ``tmp/GeneAlderson`` directory first, then requires the
    reverse writers to (re)emit the CT slices plus the RTSTRUCT/RTPLAN/RTDOSE.
    """
    out_dir = TMP_DIR / "GeneAlderson"
    if out_dir.exists():
        shutil.rmtree(out_dir)

    _run_example("full_circle.py", monkeypatch)

    assert out_dir.is_dir(), f"reverse-path output dir missing: {out_dir}"
    for name in ("generated_rtstruct.dcm", "generated_rtplan.dcm", "generated_rtdose.dcm"):
        _assert_nonempty_file(out_dir / name)
    ct_slices = list(out_dir.glob("CT_slice_*.dcm"))
    assert ct_slices, "no reverse CT slices written"
    for slice_path in ct_slices:
        _assert_nonempty_file(slice_path)
