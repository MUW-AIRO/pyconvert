from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def dicom_filepath() -> Path:
    return Path(__file__).parent.parent / "example_data" / "dicom"


@pytest.fixture(scope="session")
def reference_data_path() -> Path:
    return Path(__file__).parent.parent / "example_data" / "MrAlderson/Case1" / "processed_small"
