"""Resample one case of the released dataset onto your own isocentric grid.

The released PyConveRT dataset stores every case as NIfTI + plan JSON on its native grids (CT
grid for the CT and the masks, TPS dose grid for the doses), with the source DICOM identity in
each file's pyconvert header. This script:

1. loads one released case folder with :meth:`Case.from_nifti` - no config needed, every file is
   identified from its header (CT, plan/beam doses, structure masks, plan JSON);
2. resamples all modalities onto the grid of ``--config`` (output volume size and voxel size),
   centred on the isocentre (``--isocenter``: ``plan`` = the plan's beam isocentre, or a
   structure name such as ``PTV`` for its centre of mass);
3. writes the resampled case as NIfTI + plan JSON to ``--output-dir``.

Without ``--data-dir`` the script first writes the bundled MrAlderson phantom in the released
format (native grids, as ``example_scripts/export_dataset.py`` does) and resamples that, so it runs
offline. Run from the repo root::

    python example_scripts/resample_dataset.py
    python example_scripts/resample_dataset.py --data-dir /path/to/dataset/<patient>/<case> \\
        --output-dir ./resampled --config src/pyconvert/configs/config_large.json

Outputs default to the gitignored ``tests/example_data/tmp/resample_dataset``, so a run never
touches the committed golden data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pyconvert.case import Case
from pyconvert.constants import Modality

#: Bundled phantom case (DICOM), written in the released format when no ``--data-dir`` is given.
PHANTOM_DICOM = Path("tests/example_data/dicom/MrAlderson/Case1")
DEFAULT_WORK_DIR = Path("tests/example_data/tmp/resample_dataset")
DEFAULT_CONFIG = Path("src/pyconvert/configs/config_small.json")


def write_phantom_in_released_format(output_dir: Path) -> Path:
    """Write the bundled phantom as a released case (NIfTI + plan JSON on native grids).

    Args:
        output_dir: Folder to write the case into.

    Returns:
        Path: ``output_dir``.
    """
    case = Case.from_dicom(
        dicom_path=PHANTOM_DICOM, modalities=["CT", "RTSTRUCT", "RTPLAN", "RTDOSE"]
    )
    for modality in (Modality.CT, Modality.RTDOSE, Modality.RTSTRUCT):
        for handler in case.get_handlers(modality):
            handler.propagate_original()  # keep the native grid, no interpolation
    for handler in case.get_handlers(Modality.RTPLAN):
        handler.preprocess(interpolate=False)  # keep the native control points
    case.save_all_nifti(save_path=output_dir, save_uids=False)
    return output_dir


def resample_case(data_dir: Path, output_dir: Path, config_path: Path, isocenter: str) -> Case:
    """Load a released case, resample it onto the configured grid and save it.

    Args:
        data_dir: Released case folder (NIfTI + plan JSON written by pyconvert).
        output_dir: Folder for the resampled NIfTI + plan JSON.
        config_path: Grid config (``OUTPUT_SIZE``, ``VOXEL_SIZE``, ...).
        isocenter: ``"plan"`` or a structure name (centre of the output grid).

    Returns:
        Case: The resampled case.
    """
    case = Case.from_nifti(data_dir)
    case.preprocess_all(config_path=config_path, isocenter=isocenter)
    case.save_all_nifti(save_path=output_dir, save_uids=False)
    return case


def _print_summary(case: Case, output_dir: Path) -> None:
    ct = case.get_handler(Modality.CT)
    print("\nResampled case written.")
    print(f"  output dir : {output_dir}")
    print(
        f"  grid       : {tuple(int(n) for n in ct.output_volume_size)} voxels of "
        f"{tuple(float(v) for v in ct.output_voxel_size)} mm"
    )
    print(f"  doses      : {len(sorted(output_dir.glob('Dose_*.nii.gz')))} file(s)")
    print(f"  structures : {len(sorted(output_dir.glob('mask_*.nii.gz')))} mask(s)")
    print(f"  plans      : {len(sorted(output_dir.glob('plan_*.json')))}")


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        int: Process exit status.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data-dir", type=Path, help="released case folder (default: the bundled phantom)"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_WORK_DIR / "resampled")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="grid config JSON")
    parser.add_argument("--isocenter", default="plan", help="'plan' or a structure name")
    args = parser.parse_args(argv)

    data_dir = args.data_dir or write_phantom_in_released_format(DEFAULT_WORK_DIR / "released")
    case = resample_case(data_dir, args.output_dir, args.config, args.isocenter)
    _print_summary(case, args.output_dir)
    return 0


if __name__ == "__main__":
    main()
