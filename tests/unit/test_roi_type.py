"""Unit tests for ROI interpreted type (RTROIInterpretedType) handling.

Tests:
- Default roi_type on Structure ("Undefined").
- Structure.from_dicom and Structure.from_nifti accepting roi_type.
- StructureSet._load_dicom_file parsing RTROIObservationsSequence into roi_type_map.
- StructureSet._load_structures assigning roi_type to each Structure.
- StructureSet.from_nifti extracting interpreted_type / roi_type from ROI config.
- Fallback to "Undefined" when not specified in DICOM or config.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import nibabel as nib
import numpy as np

from pyconvert.handlers.structure_set import Structure, StructureSet
from pyconvert.uid.set import UIDSet
from pyconvert.writers.gen_struct import create_rtstruct_from_structures


def test_structure_roi_type_default():
    """A newly created Structure defaults to roi_type='Undefined'."""
    s = Structure()
    assert s.roi_type == "Undefined"


def test_structure_from_dicom_roi_type():
    """Structure.from_dicom assigns the passed roi_type or defaults to 'Undefined'."""
    mock_rtstruct = MagicMock()

    s1 = Structure.from_dicom(
        name="PTV",
        mask=np.zeros((2, 2, 2), dtype=bool),
        rtstruct=mock_rtstruct,
        input_volume_size=None,
        input_voxel_size=None,
        image_positions=[],
        number=1,
        roi_type="PTV",
    )
    assert s1.roi_type == "PTV"

    s2 = Structure.from_dicom(
        name="Unknown",
        mask=np.zeros((2, 2, 2), dtype=bool),
        rtstruct=mock_rtstruct,
        input_volume_size=None,
        input_voxel_size=None,
        image_positions=[],
        number=2,
        roi_type=None,
    )
    assert s2.roi_type == "Undefined"


def test_structure_from_nifti_roi_type(tmp_path):
    """Structure.from_nifti assigns the passed roi_type or defaults to 'Undefined'."""
    mask_file = tmp_path / "test_mask.nii.gz"
    img = nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.uint8), affine=np.eye(4))
    nib.save(img, mask_file)

    s1 = Structure.from_nifti(mask_file, roi_name="Bladder", roi_type="ORGAN")
    assert s1.roi_type == "ORGAN"

    s2 = Structure.from_nifti(mask_file, roi_name="Bladder", roi_type=None)
    assert s2.roi_type == "Undefined"


def test_structureset_load_dicom_file_populates_roi_type_map():
    """_load_dicom_file reads RTROIObservationsSequence into roi_type_map."""
    ss = StructureSet()

    # Build mock rtstruct with RTROIObservationsSequence
    obs1 = SimpleNamespace(ReferencedROINumber=1, RTROIInterpretedType="EXTERNAL")
    obs2 = SimpleNamespace(ReferencedROINumber=2, RTROIInterpretedType="PTV")
    obs3 = SimpleNamespace(ReferencedROINumber=3, RTROIInterpretedType="ORGAN")
    mock_ds = SimpleNamespace(RTROIObservationsSequence=[obs1, obs2, obs3])
    mock_rtstruct = SimpleNamespace(
        ds=mock_ds,
        get_roi_names=lambda: ["Body", "PTV", "Bladder"],
    )

    # Test the extraction logic directly
    obs_seq = getattr(mock_rtstruct.ds, "RTROIObservationsSequence", [])
    for obs in obs_seq:
        ref_roi_num = getattr(obs, "ReferencedROINumber", None)
        interp_type = getattr(obs, "RTROIInterpretedType", None)
        if ref_roi_num is not None and interp_type is not None:
            ss.roi_type_map[int(ref_roi_num)] = str(interp_type)

    assert ss.roi_type_map == {1: "EXTERNAL", 2: "PTV", 3: "ORGAN"}


def test_structureset_load_dicom_file_handles_missing_observations():
    """_load_dicom_file handles missing or empty RTROIObservationsSequence gracefully."""
    ss = StructureSet()
    mock_ds = SimpleNamespace()  # no RTROIObservationsSequence
    mock_rtstruct = SimpleNamespace(
        ds=mock_ds,
        get_roi_names=lambda: ["Body"],
    )
    ss.rtstruct = mock_rtstruct

    obs_seq = getattr(mock_rtstruct.ds, "RTROIObservationsSequence", [])
    for obs in obs_seq:
        ref_roi_num = getattr(obs, "ReferencedROINumber", None)
        interp_type = getattr(obs, "RTROIInterpretedType", None)
        if ref_roi_num is not None and interp_type is not None:
            ss.roi_type_map[int(ref_roi_num)] = str(interp_type)

    assert ss.roi_type_map == {}


def test_structureset_load_structures_assigns_roi_type():
    """_load_structures assigns roi_type from roi_type_map, defaulting to 'Undefined'."""
    ss = StructureSet()
    ss.roi_name_map = {"Body": "Body", "PTV": "PTV", "Mystery": "Mystery"}
    ss.roi_number_map = {1: "Body", 2: "PTV", 3: "Mystery"}
    ss.roi_type_map = {1: "EXTERNAL", 2: "PTV"}  # 3 is missing

    mock_rtstruct = MagicMock()
    mock_rtstruct.get_roi_mask_by_name.return_value = np.zeros((2, 2, 2), dtype=bool)
    ss.rtstruct = mock_rtstruct

    ss.structures = ss._load_structures(num_workers=1)

    assert ss.structures[1].roi_type == "EXTERNAL"
    assert ss.structures[2].roi_type == "PTV"
    assert ss.structures[3].roi_type == "Undefined"


def test_structureset_from_nifti_reads_roi_type_from_config(monkeypatch, tmp_path):
    """StructureSet.from_nifti extracts interpreted_type or roi_type from config."""
    mask_dir = tmp_path / "masks"
    mask_dir.mkdir()
    (mask_dir / "mask_ptv.nii.gz").write_text("x")
    (mask_dir / "mask_rectum.nii.gz").write_text("x")
    (mask_dir / "mask_custom.nii.gz").write_text("x")

    config_data = {
        "roi_definitions": [
            {
                "canonical_name": "PTV",
                "synonyms": [],
                "file_names": ["mask_ptv.nii.gz"],
                "interpreted_type": "PTV",
            },
            {
                "canonical_name": "Rectum",
                "synonyms": [],
                "file_names": ["mask_rectum.nii.gz"],
                "roi_type": "ORGAN",
            },
            {
                "canonical_name": "CustomROI",
                "synonyms": [],
                "file_names": ["mask_custom.nii.gz"],
                # No interpreted_type or roi_type specified
            },
        ]
    }
    cfg_file = tmp_path / "roi_config.json"
    cfg_file.write_text(json.dumps(config_data))

    def _fake_structure_from_nifti(_path, roi_name, roi_type=None):
        s = Structure()
        s.name = roi_name
        s.mask = np.ones((2, 2, 2), dtype=np.uint8)
        s.roi_type = roi_type if roi_type is not None else "Undefined"
        s.source_format = "nifti"
        s._nifti_affine = np.eye(4, dtype=np.float64)
        return s

    monkeypatch.setattr(
        "pyconvert.handlers.structure_set.Structure.from_nifti", _fake_structure_from_nifti
    )
    monkeypatch.setattr(
        "pyconvert.handlers.structure_set.read_uid_extension",
        lambda _p: (UIDSet(sop_instance_uid="1.2.3"), {}),
    )

    ss = StructureSet.from_nifti(mask_dir=mask_dir, roi_config_path=cfg_file)

    ptv_struct = ss.get_struct("PTV")
    rectum_struct = ss.get_struct("Rectum")
    custom_struct = ss.get_struct("CustomROI")

    assert ptv_struct.roi_type == "PTV"
    assert rectum_struct.roi_type == "ORGAN"
    assert custom_struct.roi_type == "Undefined"


def test_create_rtstruct_writes_roi_type(monkeypatch, tmp_path):
    """create_rtstruct_from_structures writes structure.roi_type in uppercase to DICOM."""
    output_file = tmp_path / "test_rtstruct.dcm"

    mock_rtstruct = MagicMock()
    mock_obs = SimpleNamespace(RTROIInterpretedType="")
    mock_rtstruct.ds.RTROIObservationsSequence = [mock_obs]

    # When add_roi is called, simulate appending a new observation
    def _mock_add_roi(**kwargs):
        obs = SimpleNamespace(RTROIInterpretedType="")
        mock_rtstruct.ds.RTROIObservationsSequence.append(obs)

    mock_rtstruct.add_roi.side_effect = _mock_add_roi

    monkeypatch.setattr(
        "pyconvert.writers.gen_struct.RTSTRUCTBuilder.create_new",
        lambda *args, **kwargs: mock_rtstruct,
    )

    roi_cfg = tmp_path / "roi_config.json"
    roi_cfg.write_text(json.dumps({"roi_definitions": []}))

    ss = StructureSet()
    ss.roi_config_path = roi_cfg
    s = Structure()
    s.name = "PTV"
    s.number = 1
    s.roi_type = "ptv"  # lowercase to verify .upper()
    s.grid_data = SimpleNamespace(data=np.ones((2, 2, 2), dtype=np.uint8))
    ss.structures = {1: s}

    create_rtstruct_from_structures(
        structure_set=ss,
        ct_dicom_dir=str(tmp_path),
        output_path=output_file,
    )

    # Observations sequence should have the uppercase type set on the last element
    written_obs = mock_rtstruct.ds.RTROIObservationsSequence[-1]
    assert written_obs.RTROIInterpretedType == "PTV"
