"""Command-line launcher for the RT viewer.

Opens one case in the viewer, loaded either from a folder of DICOM files or from a folder of
pyconvert NIfTI/JSON files::

    python -m pyconvert.visualizer --dicom <case folder> [--roi-config <config.json>]
    python -m pyconvert.visualizer --nifti <case folder> [--roi-config <config.json>]

Without ``--roi-config`` every structure is shown: for DICOM all ROIs of the RTSTRUCT under their
original names, for NIfTI the files identified from their pyconvert headers. With a config, DICOM
ROIs are restricted to and renamed by its alias lists, and NIfTI files without pyconvert headers
are located through its ``file_mapping``. Requires the ``viewer`` extra (PySide6, pyqtgraph).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pyconvert.case import Case

MODALITIES = ["CT", "RTDOSE", "RTSTRUCT", "RTPLAN"]


def load_case(dicom: Path | None, nifti: Path | None, roi_config: Path | None) -> Case:
    """Load the case to display.

    Args:
        dicom: Folder with the case's DICOM files, or None.
        nifti: Folder with the case's NIfTI/JSON files, or None.
        roi_config: Optional ROI config (see module docstring).

    Returns:
        Case: The loaded case.

    Raises:
        ValueError: If not exactly one of ``dicom`` and ``nifti`` is given.
    """
    if (dicom is None) == (nifti is None):
        raise ValueError("Give exactly one of --dicom or --nifti.")
    if dicom is not None:
        return Case.from_dicom(dicom_path=dicom, modalities=MODALITIES, roi_config_path=roi_config)
    assert nifti is not None
    return Case.from_nifti(nifti, roi_config_path=roi_config)


def _launch(case: Case) -> int:
    """Open the viewer window for ``case`` (Qt is imported only here)."""
    from pyconvert.visualizer.app import launch_from_case

    return launch_from_case(case)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Optional argument vector (defaults to ``sys.argv``).

    Returns:
        int: The viewer's exit code.
    """
    parser = argparse.ArgumentParser(
        prog="python -m pyconvert.visualizer",
        description="Open one RT case in the pyconvert viewer.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dicom", type=Path, help="Folder with the case's DICOM files.")
    source.add_argument("--nifti", type=Path, help="Folder with the case's NIfTI/JSON files.")
    parser.add_argument(
        "--roi-config",
        type=Path,
        default=None,
        help="Optional ROI config: DICOM - restrict/rename ROIs; NIfTI - file mapping for files "
        "without pyconvert headers. Default: show every structure.",
    )
    args = parser.parse_args(argv)
    case = load_case(args.dicom, args.nifti, args.roi_config)
    return _launch(case)


if __name__ == "__main__":
    raise SystemExit(main())
