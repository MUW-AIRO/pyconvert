from pathlib import Path

import pytest

from pyconvert.case import Case
from pyconvert.writers.reverse_case import write_case_dicom

# Modalities and identity modes for the shared reverse-path round trip.
REVERSE_MODALITIES = ["CT", "RTSTRUCT", "RTPLAN", "RTDOSE"]
REVERSE_MODES = ["reuse", "generate"]


@pytest.fixture(scope="session")
def package_code_base_path() -> Path:
    return Path(__file__).parent.parent.parent / "src/pyconvert"


@pytest.fixture(scope="session")
def dicom_filepath() -> Path:
    return Path(__file__).parent.parent / "example_data/dicom"


@pytest.fixture(scope="session")
def roi_config_path(package_code_base_path) -> Path:
    return package_code_base_path / "configs/dcm_roi_config.json"


@pytest.fixture(scope="session")
def preprocessing_config_path(package_code_base_path) -> Path:
    return package_code_base_path / "configs/config_small.json"


@pytest.fixture(scope="session")
def reverse_preprocessed_case(dicom_filepath, roi_config_path, preprocessing_config_path) -> Case:
    """Build and preprocess the MrAlderson case once for all reverse-path tests.

    Session-scoped so the read-only preprocessed case is built once and shared by
    the identity and round-trip tests.

    Returns:
        Case: The preprocessed MrAlderson case (small grid, isocenter="plan").
    """
    case = Case.from_dicom(
        dicom_path=dicom_filepath / "MrAlderson/Case1",
        modalities=REVERSE_MODALITIES,
        roi_config_path=roi_config_path,
    )
    case.preprocess_all(config_path=preprocessing_config_path, isocenter="plan")
    return case


@pytest.fixture(scope="session")
def reverse_written_case_dirs(reverse_preprocessed_case, tmp_path_factory) -> dict[str, Path]:
    """Write the preprocessed case back to DICOM once per identity mode.

    Writes into session-scoped temp dirs, one per identity mode, so every
    reverse-path test reads the same emitted DICOM without re-writing it.

    Returns:
        dict[str, Path]: Mapping of identity mode ("reuse"/"generate") to the
        directory holding that mode's written DICOM case.
    """
    base = tmp_path_factory.mktemp("reverse_circle")
    dirs: dict[str, Path] = {}
    for mode in REVERSE_MODES:
        case_dir = base / mode
        write_case_dicom(reverse_preprocessed_case, case_dir, mode=mode)
        dirs[mode] = case_dir
    return dirs
