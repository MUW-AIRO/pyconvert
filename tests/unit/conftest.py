import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from pydicom.dataset import Dataset, FileDataset


@pytest.fixture(scope="session")
def dicom_filepath() -> Path:
    """Path to test DICOM data."""
    return Path(__file__).parent.parent / "example_data" / "dicom"


@pytest.fixture(scope="session")
def reference_data_path() -> Path:
    """Path to reference processed data."""
    return Path(__file__).parent.parent / "example_data" / "MrAlderson/Case1" / "processed_small"


@pytest.fixture
def temp_output_dir():
    """Create temporary output directory for tests."""
    with tempfile.TemporaryDirectory(prefix="test_output_") as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def mock_config():
    """Mock configuration dictionary."""
    return {
        "INTERPOLATE_PLAN": False,
        "NUM_POINTS": 180,
        "OUTPUT_SIZE": [128, 128, 128],
        "OUTPUT_SIZE_LARGE": [128, 128, 320],
        "NUM_LEAVES": 80,
        "RESOLUTION": [0.3125, 0.3125, 0.625],
    }


@pytest.fixture
def mock_config_file(tmp_path, mock_config):
    """Create temporary config file."""
    config_path = tmp_path / "config.json"
    with open(config_path, "w") as f:
        json.dump(mock_config, f)
    return config_path


@pytest.fixture
def mock_isocenter():
    """Mock isocenter coordinates."""
    return np.array([0.0, 0.0, 100.0])


@pytest.fixture
def mock_image_size():
    """Mock image size."""
    return np.array([128, 128, 128])


@pytest.fixture
def mock_resolution():
    """Mock resolution."""
    return np.array([0.3125, 0.3125, 0.625])


@pytest.fixture
def mock_dicom_ct():
    """Create a mock CT DICOM file."""
    ds = FileDataset("mock_ct.dcm", {}, file_meta=Dataset())
    ds.PatientID = "TEST001"
    ds.PatientName = "Test^Patient"
    ds.Modality = "CT"
    ds.SliceLocation = 100.0
    ds.Rows = 512
    ds.Columns = 512
    ds.PixelSpacing = [0.488, 0.488]
    ds.ImagePositionPatient = [0.0, 0.0, 100.0]
    ds.RescaleSlope = 1.0
    ds.RescaleIntercept = -1024.0
    ds.pixel_array = np.random.randint(-1000, 3000, (512, 512), dtype=np.int16)
    return ds


@pytest.fixture
def mock_dicom_dose():
    """Create a mock Dose DICOM file."""
    ds = FileDataset("mock_dose.dcm", {}, file_meta=Dataset())
    ds.PatientID = "TEST001"
    ds.Modality = "RTDOSE"
    ds.Rows = 128
    ds.Columns = 128
    ds.NumberOfFrames = 128
    ds.PixelSpacing = [2.5, 2.5]
    ds.ImagePositionPatient = [0.0, 0.0, 100.0]
    ds.GridFrameOffsetVector = list(np.linspace(0, 80, 128))
    ds.DoseGridScaling = 1e-5
    ds.DoseSummationType = "PLAN"
    ds.pixel_array = np.random.randint(0, 1000, (128, 128, 128), dtype=np.uint32)

    # Mock ReferencedRTPlanSequence
    ref_plan_seq = Dataset()
    ref_frac_group_seq = Dataset()
    ref_beam_seq = Dataset()
    ref_beam_seq.ReferencedBeamNumber = 1
    ref_frac_group_seq.ReferencedBeamSequence = [ref_beam_seq]
    ref_plan_seq.ReferencedFractionGroupSequence = [ref_frac_group_seq]
    ds.ReferencedRTPlanSequence = [ref_plan_seq]

    return ds


@pytest.fixture
def mock_ct_GridData():
    """Create mock CT GridData."""
    from pyconvert.utils.grid_data import GridData

    pixel_spacing = np.array([0.488, 0.488], dtype=np.float32)
    image_positions = [np.array([0.0, 0.0, z], dtype=np.float64) for z in np.linspace(0, 100, 50)]
    voxel_size = np.array(
        [pixel_spacing[0], pixel_spacing[1], abs(image_positions[1][2] - image_positions[0][2])],
        dtype=np.float64,
    )
    ct_array = np.random.randint(-1000, 3000, (50, 512, 512), dtype=np.float64)

    return GridData(voxel_size=voxel_size, data=ct_array, voxel_origin=image_positions[0])


@pytest.fixture
def mock_patient_folder(tmp_path):
    """Create mock patient folder structure."""
    patient_dir = tmp_path / "TestPatient"
    patient_dir.mkdir()
    return patient_dir
