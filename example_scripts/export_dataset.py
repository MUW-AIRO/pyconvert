"""Export a harmonised DICOM cohort to the released NIfTI / plan-JSON dataset format.

For every case under ``--cohort-dir`` (``<patient>/<case>/`` with CT, RTSTRUCT, RTPLAN, RTDOSE;
found at any depth) this loads the case with pyconvert, keeps every object on its native grid with
interpolation off (image, dose and structure handlers ``propagate_original``; plan control points
not interpolated) and writes, into ``<patient>/Case <n>/`` under ``--output-dir`` (see
:func:`release_case_paths`; the clinical case folder name, which holds dates and free text, is not
carried over):

* ``CT.nii.gz``: planning CT (HU);
* ``Dose_0.nii.gz``: plan-sum dose (Gy); ``Dose_<n>.nii.gz``: dose of beam ``n``, if the source has
  beam doses;
* ``mask_<ROI>.nii.gz``: one binary mask per RTSTRUCT ROI, on the CT grid, named as in the
  RTSTRUCT (no ROI config is applied; the DICOM is expected to be harmonised already);
* ``plan.json``: plan / beam / control-point hierarchy.

File names carry no UIDs: each NIfTI header (and the plan JSON) carries the source object's DICOM
UIDs and references, which ``Case.from_nifti`` reads. Uses only the core
``pyconvert`` package.

One export = one pyconvert version. A run exports every case and refuses to start when
``--output-dir`` already holds anything, so a dataset is never a mix of old and new files.
``--only-missing`` resumes an interrupted run instead: cases whose folder exists are skipped, and
the run is refused when the pyconvert version recorded in ``<output-dir>/export_run.json`` is not
the current one (``--allow-version-mix`` overrides this, and the mix is recorded there). A case is
written to ``<case>.partial`` and renamed when all its files are saved, so an existing case folder
is always complete; a leftover ``.partial`` folder of a killed run is redone.

A log is written to ``<output-dir>/export.log``; the console shows progress and counts only. Run
from the repo root::

    python example_scripts/export_dataset.py --cohort-dir <dicom_harmonized> \\
        --output-dir <nifti_out> [--workers 8] [--only-missing [--allow-version-mix]]
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import pyconvert
from pyconvert.case import Case
from pyconvert.constants import Modality

MODALITIES = ["CT", "RTSTRUCT", "RTPLAN", "RTDOSE"]

#: Suffix of the folder a case is written into until all of its files are saved.
PARTIAL_SUFFIX = ".partial"
#: File at the output root recording which pyconvert version produced the export.
RUN_FILE = "export_run.json"
LOG_FILE = "export.log"


class ExportRefusedError(RuntimeError):
    """The export was not started because it would overwrite or mix exported data."""


def is_dicom_file(path: Path) -> bool:
    """Return whether a file carries the DICOM ``DICM`` magic at byte offset 128.

    Args:
        path: File to test (any extension).

    Returns:
        bool: ``True`` for a DICOM file.
    """
    try:
        with open(path, "rb") as handle:
            handle.seek(128)
            return handle.read(4) == b"DICM"
    except OSError:
        return False


def find_cases(cohort_dir: Path) -> list[Path]:
    """Find case folders at any depth: a folder that directly contains a DICOM file is a case.

    Args:
        cohort_dir: Cohort root.

    Returns:
        list[Path]: Sorted case folders.
    """
    cases: list[Path] = []

    def walk(directory: Path) -> None:
        entries = sorted(directory.iterdir())
        if any(entry.is_file() and is_dicom_file(entry) for entry in entries):
            cases.append(directory)
            return
        for entry in entries:
            if entry.is_dir():
                walk(entry)

    walk(cohort_dir)
    return sorted(cases)


def release_case_paths(cohort_dir: Path, cases: list[Path]) -> dict[Path, Path]:
    """Released folder of each case: ``<patient>/Case <n>``, relative to the output root.

    The first level under ``cohort_dir`` is the patient. For a case nested below it
    (``<patient>/<case>/``, or deeper), the parent folders are kept and the case folder itself is
    replaced by ``Case <n>``, numbered from 1 per patient in sorted order of the source folder
    names (date first in clinical exports, so chronological). The source case name is dropped
    because it carries treatment dates and free-text clinical labels.

    A case folder directly under ``cohort_dir`` is a patient folder holding its DICOM files without
    a case subfolder: it keeps its (patient) name and becomes ``<patient>/Case 1``. If
    ``cohort_dir`` itself holds the DICOM files, its own name is the patient.

    Args:
        cohort_dir: Cohort root.
        cases: Case folders under ``cohort_dir`` (as from :func:`find_cases`).

    Returns:
        dict[Path, Path]: Source case folder -> released relative folder.
    """
    by_parent: dict[Path, list[Path]] = {}
    for case_dir in sorted(cases):
        relative = case_dir.relative_to(cohort_dir)
        if len(relative.parts) >= 2:
            patient = relative.parent
        elif relative.parts:
            patient = relative
        else:
            patient = Path(cohort_dir.resolve().name)
        by_parent.setdefault(patient, []).append(case_dir)
    return {
        case_dir: parent / f"Case {n}"
        for parent, siblings in by_parent.items()
        for n, case_dir in enumerate(siblings, start=1)
    }


def keep_native_grids(case: Case) -> None:
    """Put every object of a case on its native grid with interpolation off (in place).

    Images, doses and structures keep their source voxel grid (``propagate_original``); plans
    keep their native control points (``interpolate=False``).

    Args:
        case: A case loaded with :meth:`Case.from_dicom`.
    """
    for modality in (*Modality.image_modalities(), Modality.RTDOSE, Modality.RTSTRUCT):
        for handler in case.get_handlers(modality):
            handler.propagate_original()
    for handler in case.get_handlers(Modality.RTPLAN):
        handler.preprocess(config_path=None, interpolate=False)


def export_case(case_dir: Path, output_dir: Path) -> None:
    """Export one DICOM case to NIfTI + plan JSON on its native grids.

    The files are written to ``<output_dir>.partial`` and the folder is renamed to ``output_dir``
    only after every file was saved, so ``output_dir`` exists only for a complete case. A leftover
    ``.partial`` folder (a killed earlier run) is removed first; on failure the ``.partial`` folder
    is removed again.

    Args:
        case_dir: DICOM case folder.
        output_dir: Case output folder (must not exist yet).

    Raises:
        FileExistsError: If ``output_dir`` already exists.
    """
    if output_dir.exists():
        raise FileExistsError(f"case output folder already exists: {output_dir}")
    partial = output_dir.with_name(output_dir.name + PARTIAL_SUFFIX)
    if partial.exists():
        shutil.rmtree(partial)
    case = Case.from_dicom(dicom_path=case_dir, modalities=MODALITIES, roi_config_path=None)
    keep_native_grids(case)
    partial.mkdir(parents=True)
    try:
        for handlers in case.modality_handlers.values():
            for handler in handlers.values():
                handler.save_nifti(partial, save_uids=False)  # UIDs live in the headers
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    partial.rename(output_dir)


def _export_or_error(case_dir: Path, output_dir: Path) -> str | None:
    try:
        export_case(case_dir, output_dir)
    except Exception as exc:  # reported per case; the run continues
        return f"{type(exc).__name__}: {exc}"
    return None


def pyconvert_identity() -> dict[str, Any]:
    """Describe the pyconvert code that is running, to tell two exports apart.

    Returns:
        dict: ``{"pyconvert_version", "git_commit", "git_dirty"}``. The version is None when the
        package is not installed (run from a source tree); commit and dirty flag are None when
        the package does not live in a git checkout or git is unavailable. ``git_dirty`` is True
        when tracked files differ from the commit.
    """
    try:
        version: str | None = metadata.version("pyconvert")
    except metadata.PackageNotFoundError:
        version = None
    package_dir = str(Path(pyconvert.__file__).resolve().parent)
    commit: str | None = None
    dirty: bool | None = None
    try:
        commit = (
            subprocess.run(
                ["git", "-C", package_dir, "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            ).stdout.strip()
            or None
        )
        status = subprocess.run(
            ["git", "-C", package_dir, "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout
        dirty = bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = None, None
    return {"pyconvert_version": version, "git_commit": commit, "git_dirty": dirty}


def version_mix_reason(recorded: dict[str, Any], current: dict[str, Any]) -> str | None:
    """Say why two runs cannot be shown to use the same pyconvert code, or None if they do.

    Args:
        recorded: Identity of an earlier run (an entry of ``export_run.json``).
        current: Identity of the running code (:func:`pyconvert_identity`).

    Returns:
        str | None: A one-line reason, or None when version and commit are equal, known, and
        neither run had uncommitted changes.
    """
    for key in ("pyconvert_version", "git_commit"):
        if recorded.get(key) != current.get(key):
            return f"{key} differs ({recorded.get(key)} recorded, {current.get(key)} now)"
    if current.get("git_commit") is None and current.get("pyconvert_version") is None:
        return "neither a pyconvert version nor a git commit can be determined"
    if recorded.get("git_dirty") or current.get("git_dirty"):
        return "the code had uncommitted changes, so the commit does not identify it"
    return None


def _prepare_output(
    output_dir: Path, only_missing: bool, allow_version_mix: bool
) -> list[dict[str, Any]]:
    """Check that the export may start and record this run in ``export_run.json``.

    Args:
        output_dir: Dataset output root.
        only_missing: Whether the run resumes an existing export.
        allow_version_mix: Whether a resume may add data of another pyconvert version.

    Returns:
        list[dict]: All runs recorded for this output folder, this one last.

    Raises:
        ExportRefusedError: If a full export would write into a non-empty folder, or a resume
            cannot be shown to use the pyconvert code of the earlier run(s).
    """
    existing = sorted(output_dir.iterdir()) if output_dir.exists() else []
    identity = pyconvert_identity()
    runs: list[dict[str, Any]] = []
    if existing and not only_missing:
        raise ExportRefusedError(
            f"{output_dir} is not empty. A full export writes into a new, empty folder so that "
            "all data comes from one pyconvert version; use --only-missing to resume an "
            "interrupted run."
        )
    if existing:
        run_file = output_dir / RUN_FILE
        if run_file.is_file():
            runs = list(json.loads(run_file.read_text(encoding="utf-8"))["runs"])
            reasons = {version_mix_reason(run, identity) for run in runs} - {None}
        else:
            reasons = {f"{RUN_FILE} is missing, so the version of the existing data is unknown"}
        if reasons and not allow_version_mix:
            raise ExportRefusedError(
                f"Cannot resume the export in {output_dir}: {'; '.join(sorted(reasons))}. "
                "Export into a new folder, or pass --allow-version-mix to accept a dataset "
                "produced by more than one version."
            )
    runs.append(
        {
            "started_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "only_missing": only_missing,
            **identity,
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / RUN_FILE).write_text(json.dumps({"runs": runs}, indent=2), encoding="utf-8")
    return runs


def run(
    cohort_dir: Path,
    output_dir: Path,
    workers: int = 1,
    only_missing: bool = False,
    allow_version_mix: bool = False,
) -> dict[str, int]:
    """Export the cases of a cohort.

    Args:
        cohort_dir: Harmonised DICOM cohort root.
        output_dir: Dataset output root (``<patient>/Case <n>/``). Must be empty or absent
            unless ``only_missing`` is set.
        workers: Number of parallel processes (``<= 1`` runs in-process).
        only_missing: Resume an interrupted export: skip cases whose folder exists.
        allow_version_mix: With ``only_missing``, continue although the existing data was (or
            may have been) produced by another pyconvert version.

    Returns:
        dict[str, int]: ``{"total", "exported", "skipped", "failed"}`` counts.

    Raises:
        ExportRefusedError: See :func:`_prepare_output`.
    """
    runs = _prepare_output(output_dir, only_missing, allow_version_mix)
    log = logging.getLogger("export_dataset")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    handler = logging.FileHandler(output_dir / LOG_FILE)
    handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    log.addHandler(handler)
    log.info("cohort %s -> %s", cohort_dir, output_dir)
    log.info("run %d of this export: %s", len(runs), runs[-1])
    if runs[-1]["git_dirty"]:
        log.warning("pyconvert has uncommitted changes; the commit does not identify this export")

    cases = find_cases(cohort_dir)
    released = release_case_paths(cohort_dir, cases)
    todo = []
    counts = {"total": len(cases), "exported": 0, "skipped": 0, "failed": 0}
    for case_dir in cases:
        rel = case_dir.relative_to(cohort_dir)
        out = output_dir / released[case_dir]
        log.info("%s -> %s", rel, released[case_dir])
        if out.exists():  # only reachable with only_missing; a case folder is always complete
            counts["skipped"] += 1
            log.info("[SKIP] %s (already exported)", rel)
            continue
        if out.with_name(out.name + PARTIAL_SUFFIX).exists():
            log.info("[REDO] %s (incomplete export of an interrupted run)", rel)
        todo.append((case_dir, out))

    def record(case_dir: Path, error: str | None) -> None:
        rel = case_dir.relative_to(cohort_dir)
        if error:
            counts["failed"] += 1
            log.error("[FAIL] %s: %s", rel, error)
        else:
            counts["exported"] += 1
            log.info("[OK] %s", rel)
        done = counts["exported"] + counts["failed"]
        print(f"  [{done}/{len(todo)}] failed so far: {counts['failed']}", flush=True)

    if workers <= 1:
        for case_dir, out in todo:
            record(case_dir, _export_or_error(case_dir, out))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_export_or_error, c, o): c for c, o in todo}
            for future in as_completed(futures):
                record(futures[future], future.result())
    log.info("done: %s", counts)
    return counts


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point.

    Args:
        argv: Arguments (defaults to ``sys.argv[1:]``).

    Returns:
        int: 0 if every case was exported, 1 if a case failed, 2 if the export was refused.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--cohort-dir",
        type=Path,
        required=True,
        help="cohort root; its first level is the patient (<patient>/<case>/ with DICOM files)",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--only-missing",
        action="store_true",
        help="Resume an interrupted export: skip cases that are already exported.",
    )
    parser.add_argument(
        "--allow-version-mix",
        action="store_true",
        help="With --only-missing: continue although the existing data comes from another "
        "(or an unknown) pyconvert version.",
    )
    args = parser.parse_args(argv)
    if args.allow_version_mix and not args.only_missing:
        parser.error("--allow-version-mix only applies together with --only-missing")
    try:
        counts = run(
            args.cohort_dir,
            args.output_dir,
            args.workers,
            only_missing=args.only_missing,
            allow_version_mix=args.allow_version_mix,
        )
    except ExportRefusedError as exc:
        print(f"export refused: {exc}", file=sys.stderr)
        return 2
    print(
        f"{counts['exported']} exported, {counts['skipped']} skipped, {counts['failed']} failed "
        f"of {counts['total']} cases (log: {args.output_dir / LOG_FILE})"
    )
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
