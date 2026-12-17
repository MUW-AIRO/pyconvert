"""Unit tests for ROI material and physical properties handling.

Tests:
- Default material on Structure (None).
- Property alias roi_material <-> material.
- Structure.from_dicom and Structure.from_nifti accepting material and physical_properties.
- StructureSet._load_dicom_file parsing MaterialID and ROIPhysicalPropertiesSequence.
- StructureSet._load_structures assigning material and physical_properties to each Structure.
- StructureSet.from_nifti extracting material from ROI config.
- Round-trip of material in NIfTI metadata extension (save_nifti and from_nifti).
- create_rtstruct_from_structures writing MaterialID and ROIPhysicalPropertiesSequence to DICOM.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import nibabel as nib
import numpy as np

from pyconvert.handlers.structure_set import Structure, StructureSet
from pyconvert.utils.nifti_roi_meta import write_roi_meta_extension
from pyconvert.writers.gen_struct import create_rtstruct_from_structures


def test_structure_material_default():
    """A newly created Structure defaults to material=None and physical_properties=None."""
    s = Structure()
    assert s.material is None
    assert s.roi_material is None
    assert s.physical_properties is None


def test_structure_roi_material_alias():
    """roi_material is a property alias for material."""
    s = Structure()
    s.material = "Water"
    assert s.roi_material == "Water"

    s.roi_material = "Air"
    assert s.material == "Air"

    s.roi_material = None
    assert s.material is None


def test_structure_from_dicom_material():
    """Structure.from_dicom assigns the passed material and physical_properties."""
    mock_rtstruct = MagicMock()

    s1 = Structure.from_dicom(
        name="Rectum_W",
        mask=np.zeros((2, 2, 2), dtype=bool),
        rtstruct=mock_rtstruct,
        input_volume_size=None,
        input_voxel_size=None,
        image_positions=[],
        number=1,
        roi_type="ORGAN",
        material="Water",
        physical_properties={"REL_MASS_DENSITY": 1.0},
    )
    assert s1.material == "Water"
    assert s1.roi_material == "Water"
    assert s1.physical_properties == {"REL_MASS_DENSITY": 1.0}

    s2 = Structure.from_dicom(
        name="Bladder",
        mask=np.zeros((2, 2, 2), dtype=bool),
        rtstruct=mock_rtstruct,
        input_volume_size=None,
        input_voxel_size=None,
        image_positions=[],
        number=2,
        roi_type="ORGAN",
    )
    assert s2.material is None
    assert s2.physical_properties is None


def test_structure_from_nifti_material(tmp_path):
    """Structure.from_nifti assigns passed material and reads from NIfTI metadata extension."""
    mask_file = tmp_path / "test_mask.nii.gz"
    img = nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.uint8), affine=np.eye(4))
    nib.save(img, mask_file)

    # 1. Passed as argument
    s1 = Structure.from_nifti(mask_file, roi_name="Rectum_W", material="Water")
    assert s1.material == "Water"

    # 2. Read from NIfTI metadata extension
    mask_file_meta = tmp_path / "test_mask_meta.nii.gz"
    nib.save(img, mask_file_meta)
    write_roi_meta_extension(
        mask_file_meta,
        number=5,
        name="Rectum_W",
        material="Water",
        physical_properties={"REL_MASS_DENSITY": 1.0},
    )
    s2 = Structure.from_nifti(mask_file_meta, roi_name="Rectum_W")
    assert s2.number == 5
    assert s2.material == "Water"
    assert s2.physical_properties == {"REL_MASS_DENSITY": 1.0}


def test_structureset_load_dicom_file_populates_material_maps():
    """_load_dicom_file reads MaterialID and ROIPhysicalPropertiesSequence into maps."""
    ss = StructureSet()

    # Mock observation with material and physical properties
    elem1 = SimpleNamespace(
        ROIElementalCompositionAtomicNumber=1,
        ROIElementalCompositionAtomicMassFraction=0.1119,
    )
    elem2 = SimpleNamespace(
        ROIElementalCompositionAtomicNumber=8,
        ROIElementalCompositionAtomicMassFraction=0.8881,
    )
    prop1 = SimpleNamespace(
        ROIPhysicalProperty="REL_MASS_DENSITY",
        ROIPhysicalPropertyValue="1.0",
    )
    prop2 = SimpleNamespace(
        ROIPhysicalProperty="ELEM_FRACTION",
        ROIPhysicalPropertyValue="0",
        ROIElementalCompositionSequence=[elem1, elem2],
    )
    obs1 = SimpleNamespace(
        ReferencedROINumber=1,
        RTROIInterpretedType="ORGAN",
        MaterialID="Water",
        ROIPhysicalPropertiesSequence=[prop1, prop2],
    )
    obs2 = SimpleNamespace(
        ReferencedROINumber=2,
        RTROIInterpretedType="PTV",
    )
    mock_ds = SimpleNamespace(
        RTROIObservationsSequence=[obs1, obs2],
        StructureSetROISequence=[
            SimpleNamespace(ROINumber=1, ROIName="Rectum_W"),
            SimpleNamespace(ROINumber=2, ROIName="PTV"),
        ],
    )
    mock_rtstruct = SimpleNamespace(
        ds=mock_ds,
        get_roi_names=lambda: ["Rectum_W", "PTV"],
    )

    ss.rtstruct = mock_rtstruct
    ss.extract_uids_from_dicom = MagicMock()
    ss._extract_referenced_uids = MagicMock()
    ss.make_struct = MagicMock(return_value=mock_rtstruct)

    # Call _load_dicom_file
    ss._load_dicom_file(mock_ds, roi_config_path=None, dicom_series_path=MagicMock())

    assert ss.roi_material_map == {1: "Water"}
    assert 1 in ss.roi_physical_properties_map
    assert ss.roi_physical_properties_map[1]["REL_MASS_DENSITY"] == 1.0
    assert ss.roi_physical_properties_map[1]["elemental_composition"] == [
        {"atomic_number": 1, "atomic_mass_fraction": 0.1119},
        {"atomic_number": 8, "atomic_mass_fraction": 0.8881},
    ]
    assert 2 not in ss.roi_material_map
    assert 2 not in ss.roi_physical_properties_map


def test_structureset_load_structures_assigns_material():
    """_load_structures assigns material and physical_properties to Structure."""
    ss = StructureSet()
    ss.roi_number_map = {1: "Rectum_W", 2: "PTV"}
    ss.roi_name_map = {"Rectum_W": "Rectum_W", "PTV": "PTV"}
    ss.roi_type_map = {1: "ORGAN", 2: "PTV"}
    ss.roi_material_map = {1: "Water"}
    ss.roi_physical_properties_map = {1: {"REL_MASS_DENSITY": 1.0}}

    mock_rtstruct = MagicMock()
    mock_rtstruct.get_roi_mask_by_name.return_value = np.zeros((2, 2, 2), dtype=bool)
    ss.rtstruct = mock_rtstruct

    structures = ss._load_structures(num_workers=1)
    assert structures[1].material == "Water"
    assert structures[1].physical_properties == {"REL_MASS_DENSITY": 1.0}
    assert structures[2].material is None
    assert structures[2].physical_properties is None


def test_structureset_from_nifti_extracts_material_from_config(tmp_path):
    """from_nifti extracts material from ROI config JSON."""
    mask_dir = tmp_path / "masks"
    mask_dir.mkdir()
    mask_file = mask_dir / "mask_Rectum_W.nii.gz"
    img = nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.uint8), affine=np.eye(4))
    nib.save(img, mask_file)

    roi_cfg = tmp_path / "roi_config.json"
    roi_cfg.write_text(
        json.dumps(
            {
                "roi_definitions": [
                    {
                        "canonical_name": "Rectum_W",
                        "file_names": ["mask_Rectum_W.nii.gz"],
                        "interpreted_type": "ORGAN",
                        "material": "Water",
                    }
                ]
            }
        )
    )

    ss = StructureSet.from_nifti(mask_dir=mask_dir, roi_config_path=roi_cfg)
    rectum_struct = ss.get_struct("Rectum_W")
    assert rectum_struct.material == "Water"
    assert rectum_struct.roi_material == "Water"


def test_structure_save_nifti_preserves_material(tmp_path):
    """Structure.save_nifti embeds material and physical_properties in NIfTI metadata extension."""
    save_dir = tmp_path / "output"
    s = Structure()
    s.name = "Rectum_W"
    s.number = 3
    s.material = "Water"
    s.physical_properties = {"REL_MASS_DENSITY": 1.0}
    s.mask = np.zeros((2, 2, 2), dtype=np.uint8)
    s.input_volume_size = np.array([2, 2, 2], dtype=np.int32)
    s.input_voxel_size = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    s.image_positions = [np.zeros(3)]
    s._nifti_affine = np.eye(4)

    s.save_nifti(save_dir, save_original=True)

    saved_mask = save_dir / "mask_Rectum_W.nii.gz"
    assert saved_mask.exists()

    loaded = Structure.from_nifti(saved_mask, roi_name="Rectum_W")
    assert loaded.number == 3
    assert loaded.material == "Water"
    assert loaded.physical_properties == {"REL_MASS_DENSITY": 1.0}


def test_create_rtstruct_writes_material(monkeypatch, tmp_path):
    """create_rtstruct_from_structures writes MaterialID and physical properties to DICOM."""
    output_file = tmp_path / "test_rtstruct.dcm"

    mock_rtstruct = MagicMock()
    mock_obs = SimpleNamespace(RTROIInterpretedType="")
    mock_rtstruct.ds.RTROIObservationsSequence = [mock_obs]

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
    s.name = "Rectum_W"
    s.number = 1
    s.roi_type = "ORGAN"
    s.material = "Water"
    s.physical_properties = {
        "REL_MASS_DENSITY": 1.0,
        "ELEM_FRACTION": 0,
        "elemental_composition": [{"atomic_number": 1, "atomic_mass_fraction": 0.1119}],
    }
    s.grid_data = SimpleNamespace(data=np.ones((2, 2, 2), dtype=np.uint8))
    ss.structures = {1: s}

    create_rtstruct_from_structures(
        structure_set=ss,
        ct_dicom_dir=str(tmp_path),
        output_path=output_file,
    )

    written_obs = mock_rtstruct.ds.RTROIObservationsSequence[-1]
    assert written_obs.MaterialID == "Water"
    assert hasattr(written_obs, "ROIPhysicalPropertiesSequence")
    assert len(written_obs.ROIPhysicalPropertiesSequence) == 2
    prop_names = [p.ROIPhysicalProperty for p in written_obs.ROIPhysicalPropertiesSequence]
    assert "REL_MASS_DENSITY" in prop_names
    assert "ELEM_FRACTION" in prop_names
