"""Regenerate the MrAlderson golden references.

Rewrites the committed smoke-test references:

    tests/example_data/processed_small/<Patient>/<Case>/
    tests/example_data/processed_large/<Patient>/<Case>/

The forward preprocessing pipeline is re-run on the golden Patient/Case folders under
``tests/example_data/dicom`` (``MrAlderson/Case1`` and ``MrAlderson/Case2``; the anatomical
``MrAlderson_*`` showcase variants are verified dynamically by tests without committing extra
golden NIfTIs) for both the small and large grid configs. The produced
NIfTI and plan JSON files are copied into the matching ``<Patient>/<Case>``
reference directory with the per-instance UID suffix stripped from each filename
(``CT_<uid>.nii.gz`` -> ``CT.nii.gz``, ``Dose_<key>_<uid>.nii.gz`` ->
``Dose_<key>.nii.gz``, ``mask_<Name>_<uid>.nii.gz`` -> ``mask_<Name>.nii.gz``,
``plan_<uid>.json`` -> ``plan.json``).

The pipeline is deterministic (arrays and the embedded ``PYCONVERT_DICOM_UIDS_V1``
header/plan UIDs are stable across runs), so running this tool on an unchanged
tree reproduces the existing references bit-for-bit and ``git status
tests/example_data/`` stays clean. The tool only re-runs and replaces; the smoke
suite (``pytest tests/smoke``) verifies correctness.

Files in the reference directory that the pipeline does not produce are left
untouched. A run that finds no case folder, or a case for which the pipeline
produced no output file, raises an error.

Procedure:

    1. Run:   uv run python scripts/regenerate_reference.py
    2. Inspect the diff:   git diff -- tests/example_data/
    3. Verify the change is intended and scientifically correct. Do not commit
       an unexplained diff; find its cause in the code instead.
    4. Re-run the smoke suite:   uv run pytest tests/smoke -v
    5. Commit, describing the output change in the message.

Use ``--yes`` to skip the confirmation prompt.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import cast

import nibabel as nib
import numpy as np
from nibabel.nifti1 import Nifti1Image

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))

from pyconvert.preprocess import Preprocessor  # noqa: E402  (needs src on sys.path first)

DICOM_PATH = PROJECT / "tests/example_data/dicom"
# Reference roots: each case is written to ``<root>/<Patient>/<Case>``, mirroring the
# Patient/Case layout of the DICOM tree and of the pipeline's own output.
REF_SMALL = PROJECT / "tests/example_data/processed_small"
REF_LARGE = PROJECT / "tests/example_data/processed_large"
CONFIG_SMALL = PROJECT / "src/pyconvert/configs/config_small.json"
CONFIG_LARGE = PROJECT / "src/pyconvert/configs/config_large.json"
ROI_CONFIG = PROJECT / "src/pyconvert/configs/dcm_roi_config.json"
MODALITIES = ["CT", "RTDOSE", "RTSTRUCT", "RTPLAN"]
# Only the baseline MrAlderson cases carry committed NIfTI golden references; the
# anatomical MrAlderson_* variants are verified dynamically by tests.
GOLDEN_PATIENTS = frozenset({"MrAlderson"})


def normalize_output_name(name: str) -> str:
    """Map a pipeline output filename to its committed golden name.

    Strips the volatile per-instance UID suffix that the pipeline appends to each
    output, matching the normalisation under which the references were committed.

    Args:
        name: A pipeline output filename, e.g. ``CT_<uid>.nii.gz``,
            ``Dose_<key>_<uid>.nii.gz``, ``mask_<Name>_<uid>.nii.gz``, or
            ``plan_<uid>.json``.

    Returns:
        The normalised golden filename (``CT.nii.gz``, ``Dose_<key>.nii.gz``,
        ``mask_<Name>.nii.gz``, ``plan.json``). Any other name is returned
        unchanged.
    """
    if name.startswith("plan_") and name.endswith(".json"):
        return "plan.json"
    if name.endswith(".nii.gz"):
        parts = name[: -len(".nii.gz")].split("_")
        if name.startswith("CT_"):
            return "CT.nii.gz"
        if name.startswith("Dose_"):
            # Dose_<key>_<uid>.nii.gz -> Dose_<key>.nii.gz (keep the dose key).
            return f"Dose_{parts[1]}.nii.gz"
        if name.startswith("mask_"):
            # mask_<Name>_<uid>.nii.gz -> mask_<Name>.nii.gz (strip trailing uid).
            structure_name = "_".join(parts[1:-1])
            return f"mask_{structure_name}.nii.gz"
    return name


def regenerate(config_path: Path, ref_root: Path, label: str) -> list[Path]:
    """Run preprocessing for one grid config and write the normalised outputs of every case.

    Each Patient/Case folder under ``DICOM_PATH`` is processed and its outputs are copied
    to ``ref_root/<Patient>/<Case>``, the same relative path the pipeline writes to.

    Args:
        config_path: Grid/resampling config (``config_small.json`` or
            ``config_large.json``).
        ref_root: Golden reference root to write the per-case directories under.
        label: Short label for logging (``small`` / ``large``).

    Returns:
        The per-case reference directories that were written, in case order.

    Raises:
        RuntimeError: If no case folder is found, if a preprocessing run reports
            failure, or if the pipeline produced no output file for a case.
    """
    print(f"\n[{label}] Preprocessing {DICOM_PATH} ...")
    output_root = Path(tempfile.mkdtemp(prefix=f"ref_regen_{label}_"))
    written: list[Path] = []
    try:
        preproc = Preprocessor(input_folder=DICOM_PATH, source_format="dicom")
        case_folders = [
            folder
            for folder in preproc.get_case_folders()
            if folder.relative_to(DICOM_PATH).parts[0] in GOLDEN_PATIENTS
        ]
        if not case_folders:
            raise RuntimeError(f"[{label}] No golden Patient/Case folder found under {DICOM_PATH}.")

        for case_folder in case_folders:
            case_name = case_folder.relative_to(DICOM_PATH).as_posix()
            success = preproc.process_case(
                case_folder=case_folder,
                output_folder=output_root,
                config_path=config_path,
                isocenter="plan",
                modalities=MODALITIES,
                roi_config_path=ROI_CONFIG,
                save_format="nifti",
            )
            if not success:
                raise RuntimeError(
                    f"Preprocessing failed for {label} / {case_name}: {preproc.errors}"
                )

            case_dir = output_root / case_name
            produced = sorted(case_dir.glob("*.nii.gz")) + sorted(case_dir.glob("plan_*.json"))
            if not produced:
                raise RuntimeError(
                    f"[{label}] The pipeline produced no output file under {case_dir} for "
                    f"case {case_name}; refusing to report the references as regenerated."
                )

            ref_dir = ref_root / case_name
            ref_dir.mkdir(parents=True, exist_ok=True)
            print(f"[{label}] Writing normalised outputs of {case_name} to {ref_dir} ...")
            for src in produced:
                dst_name = normalize_output_name(src.name)
                shutil.copy2(src, ref_dir / dst_name)
                print(f"  {src.name} -> {dst_name}")
            written.append(ref_dir)
        print(f"[{label}] Done ({len(written)} case(s)).")
    finally:
        shutil.rmtree(output_root, ignore_errors=True)
    return written


def verify(ref_dir: Path, label: str) -> None:
    """Print a quick sanity summary of a regenerated reference directory.

    Args:
        ref_dir: The regenerated golden reference directory.
        label: Short label for logging (``small`` / ``large``).
    """
    print(f"\n[{label}] Verification:")
    for mask_path in sorted(ref_dir.glob("mask_*.nii.gz")):
        name = mask_path.name.removesuffix(".nii.gz").removeprefix("mask_")
        mask = np.asarray(cast(Nifti1Image, nib.load(mask_path)).get_fdata())
        print(f"  {name:<25} {int(np.sum(mask > 0)):7d} vox")
    plan_path = ref_dir / "plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        print(f"  plan beams: {len(plan.get('BeamSequence', []))}")


def main(argv: list[str] | None = None) -> int:
    """Regenerate the small and large MrAlderson golden references.

    Args:
        argv: Optional argument list (defaults to ``sys.argv``).

    Returns:
        Process exit code (0 on success, 0 on a declined confirmation).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip the confirmation prompt (overwrite references non-interactively).",
    )
    args = parser.parse_args(argv)

    if not args.yes:
        print("Regenerating the MrAlderson golden references (overwrites committed ground truth).")
        confirm = input("Continue? [y/N] ").strip().lower()
        if confirm != "y":
            print("Aborted.")
            return 0

    for config_path, ref_root, label in (
        (CONFIG_SMALL, REF_SMALL, "small"),
        (CONFIG_LARGE, REF_LARGE, "large"),
    ):
        for ref_dir in regenerate(config_path, ref_root, label):
            verify(ref_dir, f"{label} / {ref_dir.relative_to(ref_root).as_posix()}")

    print("\nReferences regenerated. Inspect the diff (git diff -- tests/example_data/),")
    print("verify it is intended, then re-run: uv run pytest tests/smoke -v")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
