"""Unit tests for the PYCONVERT_ROI_META_V1 NIfTI header extension.

Covers the round-trip of an ROI number/name through the header, header-vs-mint
authority at the Structure level, coexistence with the separate UID extension, and
the has/remove helpers.
"""

import nibabel as nib
import numpy as np
import pytest

from pyconvert.handlers.structure_set import Structure
from pyconvert.uid.nifti import EXTENSION_CODE as UID_EXTENSION_CODE
from pyconvert.uid.nifti import read_uid_extension, write_uid_extension
from pyconvert.uid.set import UIDSet
from pyconvert.utils.nifti_roi_meta import (
    ROI_META_EXTENSION_CODE,
    has_roi_meta_extension,
    read_roi_meta_extension,
    remove_roi_meta_extension,
    write_roi_meta_extension,
)


def _make_mask(path):
    """Write a minimal 3-D uint8 mask NIfTI to ``path``."""
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.uint8), np.eye(4)), path)


def test_roi_meta_write_read_roundtrip(tmp_path):
    p = tmp_path / "mask_PTV.nii.gz"
    _make_mask(p)

    write_roi_meta_extension(p, number=3, name="PTV")

    assert read_roi_meta_extension(p) == (3, "PTV")
    assert has_roi_meta_extension(p)


def test_roi_meta_absent_returns_none(tmp_path):
    p = tmp_path / "mask.nii.gz"
    _make_mask(p)

    assert read_roi_meta_extension(p) == (None, None)
    assert not has_roi_meta_extension(p)


def test_roi_meta_none_number(tmp_path):
    p = tmp_path / "mask.nii.gz"
    _make_mask(p)

    write_roi_meta_extension(p, number=None, name="Body")

    assert read_roi_meta_extension(p) == (None, "Body")


def test_roi_meta_remove(tmp_path):
    p = tmp_path / "mask.nii.gz"
    _make_mask(p)
    write_roi_meta_extension(p, number=7, name="Rectum")

    assert remove_roi_meta_extension(p) is True
    assert not has_roi_meta_extension(p)
    assert read_roi_meta_extension(p) == (None, None)
    # Removing again is a no-op.
    assert remove_roi_meta_extension(p) is False


def test_roi_meta_overwrite_false_raises(tmp_path):
    p = tmp_path / "mask.nii.gz"
    _make_mask(p)
    write_roi_meta_extension(p, number=1, name="PTV")

    with pytest.raises(ValueError, match="already exists"):
        write_roi_meta_extension(p, number=2, name="PTV", overwrite=False)


def test_roi_meta_and_uid_coexist_in_distinct_extensions(tmp_path):
    """ROI-meta (code 6) and UID (code 0) live in separate extensions, independently."""
    p = tmp_path / "mask.nii.gz"
    _make_mask(p)

    write_uid_extension(p, UIDSet(sop_instance_uid="1.2.3"))
    write_roi_meta_extension(p, number=4, name="Bladder")

    # Both readable and unaffected by each other.
    assert read_roi_meta_extension(p) == (4, "Bladder")
    assert read_uid_extension(p)[0].sop_instance_uid == "1.2.3"

    codes = {ext.get_code() for ext in nib.load(p).header.extensions}
    assert {UID_EXTENSION_CODE, ROI_META_EXTENSION_CODE} <= codes
    assert UID_EXTENSION_CODE != ROI_META_EXTENSION_CODE

    # Removing ROI-meta leaves the UID extension intact.
    remove_roi_meta_extension(p)
    assert read_uid_extension(p)[0].sop_instance_uid == "1.2.3"


def test_structure_from_nifti_header_number_is_authoritative(tmp_path):
    """A mask carrying a header number -> Structure.from_nifti adopts it."""
    p = tmp_path / "mask_PTV.nii.gz"
    _make_mask(p)
    write_roi_meta_extension(p, number=5, name="PTV")

    structure = Structure.from_nifti(p, "PTV")

    assert structure.number == 5


def test_structure_from_nifti_headerless_number_is_none(tmp_path):
    """A header-less mask -> Structure.from_nifti leaves number None (minted later)."""
    p = tmp_path / "mask_PTV.nii.gz"
    _make_mask(p)

    structure = Structure.from_nifti(p, "PTV")

    assert structure.number is None


def test_roi_meta_roi_type_roundtrip_and_header_wins(tmp_path):
    """The ROI type is stored in the header and preferred over a config-supplied type."""
    p = tmp_path / "mask_PTV.nii.gz"
    _make_mask(p)
    write_roi_meta_extension(p, number=17, name="PTV", roi_type="PTV")

    assert Structure.from_nifti(p, "PTV").roi_type == "PTV"
    assert Structure.from_nifti(p, "PTV", roi_type="ORGAN").roi_type == "PTV"


def test_roi_type_falls_back_to_config_without_header_type(tmp_path):
    """Masks written before roi_type was stored keep using the config (or Undefined)."""
    p = tmp_path / "mask_PTV.nii.gz"
    _make_mask(p)
    write_roi_meta_extension(p, number=17, name="PTV")

    assert Structure.from_nifti(p, "PTV", roi_type="PTV").roi_type == "PTV"
    assert Structure.from_nifti(p, "PTV").roi_type == "Undefined"


def test_structure_save_nifti_writes_modality_and_roi_type(tmp_path):
    """A saved mask carries Modality RTSTRUCT in the UID header and its ROI type."""
    from pyconvert.uid.nifti import read_object_info
    from pyconvert.utils.nifti_roi_meta import read_roi_meta_dict

    structure = Structure()
    structure.name, structure.number, structure.roi_type = "CTV", 1, "CTV"
    structure.mask = np.ones((2, 2, 2), dtype=np.uint8)
    structure.input_voxel_size = np.array([1.0, 1.0, 2.0])
    structure.image_positions = [np.array([0.0, 0.0, float(z)]) for z in (0, 2)]
    uid_set = UIDSet(sop_instance_uid="1.2.3.rs")
    structure.save_nifti(tmp_path, save_uids=True, uid_set=uid_set, save_original=True)

    path = tmp_path / "mask_CTV_1.2.3.rs.nii.gz"
    assert read_object_info(path) == {"Modality": "RTSTRUCT"}
    assert read_roi_meta_dict(path)["roi_type"] == "CTV"
    reloaded = Structure.from_nifti(path, "CTV")
    assert (reloaded.number, reloaded.roi_type) == (1, "CTV")


def _write_legacy_roi_meta(path, number, name):
    """Write an ROI-meta extension the way files from before the marker rename carry it."""
    import json

    img = nib.load(path)
    raw = json.dumps({"magic": "RTMLC_ROI_META_V1", "number": number, "name": name}).encode()
    raw += b"\x00" * ((16 - len(raw) % 16) % 16)
    img.header.extensions.append(nib.nifti1.Nifti1Extension(ROI_META_EXTENSION_CODE, raw))
    nib.save(img, path)


def test_legacy_roi_meta_marker_is_read(tmp_path):
    """A mask written with the old marker name still yields its ROI number and name."""
    p = tmp_path / "mask_PTV.nii.gz"
    _make_mask(p)
    _write_legacy_roi_meta(p, number=4, name="PTV")

    assert has_roi_meta_extension(p)
    assert read_roi_meta_extension(p) == (4, "PTV")


def test_rewriting_legacy_roi_meta_marker_replaces_it(tmp_path):
    """Rewriting a legacy mask's ROI metadata leaves one extension, under the current marker."""
    p = tmp_path / "mask_PTV.nii.gz"
    _make_mask(p)
    _write_legacy_roi_meta(p, number=4, name="PTV")

    write_roi_meta_extension(p, number=5, name="PTV")

    contents = [
        ext.get_content()
        for ext in nib.load(p).header.extensions
        if ext.get_code() == ROI_META_EXTENSION_CODE
    ]
    assert len(contents) == 1
    assert b"PYCONVERT_ROI_META_V1" in contents[0]
    assert read_roi_meta_extension(p) == (5, "PTV")
