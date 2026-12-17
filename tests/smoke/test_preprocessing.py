import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from pyconvert.preprocess import Preprocessor
from tests.utils.reference_fit import (
    assert_nifti_case_exact_reference,
    assert_nifti_case_near_perfect_reference,
    assert_numpy_case_fits_reference,
    assert_pipeline_outputs,
)

PROJECT_SRC_PATH = Path(__file__).parent.parent.parent
ROI_CONFIG = PROJECT_SRC_PATH / "src/pyconvert/configs/dcm_roi_config.json"
CONFIG_SMALL = PROJECT_SRC_PATH / "src/pyconvert/configs/config_small.json"
CONFIG_LARGE = PROJECT_SRC_PATH / "src/pyconvert/configs/config_large.json"
MODALITIES = ["CT", "RTDOSE", "RTSTRUCT", "RTPLAN"]


@pytest.fixture(scope="module")
def numpy_smoke_small_run(dicom_filepath):
    output_root = Path(tempfile.mkdtemp(prefix="preprocess_smoke_numpy_small_"))
    preprocessor = Preprocessor(input_folder=dicom_filepath, source_format="dicom")

    case_folder = preprocessor.get_case_folders()[0]
    success = preprocessor.process_case(
        case_folder=case_folder,
        output_folder=output_root,
        config_path=CONFIG_SMALL,
        isocenter="plan",
        modalities=MODALITIES,
        roi_config_path=ROI_CONFIG,
        save_format="numpy",
    )

    yield output_root / case_folder.relative_to(preprocessor.input_folder), success
    shutil.rmtree(output_root, ignore_errors=True)


@pytest.fixture(scope="module")
def numpy_smoke_large_run(dicom_filepath):
    output_root = Path(tempfile.mkdtemp(prefix="preprocess_smoke_numpy_large_"))
    preprocessor = Preprocessor(input_folder=dicom_filepath, source_format="dicom")

    case_folder = preprocessor.get_case_folders()[0]
    success = preprocessor.process_case(
        case_folder=case_folder,
        output_folder=output_root,
        config_path=CONFIG_LARGE,
        isocenter="plan",
        modalities=MODALITIES,
        roi_config_path=ROI_CONFIG,
        save_format="numpy",
    )

    yield output_root / case_folder.relative_to(preprocessor.input_folder), success
    shutil.rmtree(output_root, ignore_errors=True)


@pytest.fixture(scope="module")
def numpy_batch_smoke_run(dicom_filepath):
    output_root = Path(tempfile.mkdtemp(prefix="preprocess_smoke_numpy_batch_"))
    preprocessor = Preprocessor(input_folder=dicom_filepath, source_format="dicom")

    summary = preprocessor.process_all_cases(
        output_folder=output_root,
        config_path=CONFIG_SMALL,
        isocenter="plan",
        modalities=MODALITIES,
        roi_config_path=ROI_CONFIG,
        save_format="numpy",
        skip_errors=False,
    )

    yield output_root, summary, preprocessor
    shutil.rmtree(output_root, ignore_errors=True)


@pytest.fixture(scope="module")
def nifti_smoke_case(dicom_filepath):
    output_root = Path(tempfile.mkdtemp(prefix="preprocess_smoke_nifti_"))
    preprocessor = Preprocessor(input_folder=dicom_filepath, source_format="dicom")

    case_folder = preprocessor.get_case_folders()[0]
    success = preprocessor.process_case(
        case_folder=case_folder,
        output_folder=output_root,
        config_path=CONFIG_SMALL,
        isocenter="plan",
        modalities=MODALITIES,
        roi_config_path=ROI_CONFIG,
        save_format="nifti",
    )

    yield output_root / case_folder.relative_to(preprocessor.input_folder), success
    shutil.rmtree(output_root, ignore_errors=True)


@pytest.fixture(scope="module")
def nifti_smoke_large_case(dicom_filepath):
    output_root = Path(tempfile.mkdtemp(prefix="preprocess_smoke_nifti_large_"))
    preprocessor = Preprocessor(input_folder=dicom_filepath, source_format="dicom")

    case_folder = preprocessor.get_case_folders()[0]
    success = preprocessor.process_case(
        case_folder=case_folder,
        output_folder=output_root,
        config_path=CONFIG_LARGE,
        isocenter="plan",
        modalities=MODALITIES,
        roi_config_path=ROI_CONFIG,
        save_format="nifti",
    )

    yield output_root / case_folder.relative_to(preprocessor.input_folder), success
    shutil.rmtree(output_root, ignore_errors=True)


def test_smoke_full_pipeline_numpy_batch(numpy_batch_smoke_run):
    output_root, summary, preprocessor = numpy_batch_smoke_run

    assert summary["total"] > 0
    assert summary["failed"] == 0, f"Pipeline failures: {preprocessor.errors}"
    assert summary["successful"] == summary["total"]

    produced_case_dirs = []
    for p in output_root.iterdir():
        if p.is_dir():
            for c in p.iterdir():
                if c.is_dir():
                    produced_case_dirs.append(c)
    produced_case_dirs = sorted(produced_case_dirs)
    assert produced_case_dirs, f"No case output directory in {output_root}"

    for case_dir in produced_case_dirs:
        assert_pipeline_outputs(case_dir, "npy")


def test_smoke_numpy_arrays_are_3d(numpy_smoke_small_run):
    case_dir, success = numpy_smoke_small_run
    assert success

    ct = np.load(sorted(case_dir.glob("CT_*.npy"))[0])
    dose = np.load(sorted(case_dir.glob("Dose_*_*.npy"))[0])
    mask = np.load(sorted(case_dir.glob("mask_*_*.npy"))[0])

    assert ct.ndim == 3
    assert dose.ndim == 3
    assert mask.ndim == 3
    assert set(np.unique(mask)).issubset({0, 1})


def test_smoke_numpy_matches_processed_small(numpy_smoke_small_run):
    case_dir, success = numpy_smoke_small_run
    assert success

    reference_case_dir = (
        Path(__file__).parent.parent / "example_data/processed_small/MrAlderson/Case1"
    )
    assert_numpy_case_fits_reference(case_dir, reference_case_dir)


def test_smoke_numpy_matches_processed_large(numpy_smoke_large_run):
    case_dir, success = numpy_smoke_large_run
    assert success

    reference_case_dir = (
        Path(__file__).parent.parent / "example_data/processed_large/MrAlderson/Case1"
    )
    assert_numpy_case_fits_reference(case_dir, reference_case_dir)


def test_smoke_full_pipeline_nifti(nifti_smoke_case):
    case_dir, success = nifti_smoke_case
    assert success
    assert_pipeline_outputs(case_dir, "nii.gz")


def test_smoke_nifti_matches_processed_small_near_perfect(nifti_smoke_case):
    case_dir, success = nifti_smoke_case
    assert success

    reference_case_dir = (
        Path(__file__).parent.parent / "example_data/processed_small/MrAlderson/Case1"
    )
    assert_nifti_case_near_perfect_reference(case_dir, reference_case_dir)


def test_smoke_nifti_matches_processed_large_near_perfect(nifti_smoke_large_case):
    case_dir, success = nifti_smoke_large_case
    assert success

    reference_case_dir = (
        Path(__file__).parent.parent / "example_data/processed_large/MrAlderson/Case1"
    )
    assert_nifti_case_near_perfect_reference(case_dir, reference_case_dir)


def test_smoke_nifti_matches_processed_small_exact(nifti_smoke_case):
    """Voxel-wise comparison against the committed NIfTI reference, small grid.

    Exact masks, CT/dose within a small element-wise tolerance. Catches spatial
    regressions that the aggregate ``near_perfect`` check would miss.
    """
    case_dir, success = nifti_smoke_case
    assert success

    reference_case_dir = (
        Path(__file__).parent.parent / "example_data/processed_small/MrAlderson/Case1"
    )
    assert_nifti_case_exact_reference(case_dir, reference_case_dir)


def test_smoke_nifti_matches_processed_large_exact(nifti_smoke_large_case):
    """Voxel-wise comparison against the committed NIfTI reference, large grid.

    Large-grid counterpart of ``test_smoke_nifti_matches_processed_small_exact``.
    """
    case_dir, success = nifti_smoke_large_case
    assert success

    reference_case_dir = (
        Path(__file__).parent.parent / "example_data/processed_large/MrAlderson/Case1"
    )
    assert_nifti_case_exact_reference(case_dir, reference_case_dir)
