"""Tests for NIfTI UID storage utilities."""

import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from pyconvert.uid.nifti import (
    EXTENSION_CODE,
    has_uid_extension,
    read_uid_extension,
    remove_uid_extension,
    write_uid_extension,
)
from pyconvert.uid.set import UIDSet


@pytest.fixture
def temp_nifti_file():
    """Create a temporary NIfTI file for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a simple 3D volume
        data = np.random.rand(10, 10, 10).astype(np.float32)
        affine = np.eye(4)
        img = nib.Nifti1Image(data, affine)

        nifti_path = Path(tmpdir) / "test.nii.gz"
        nib.save(img, nifti_path)

        yield nifti_path


@pytest.fixture
def uid_set():
    """Create a UIDSet for testing."""
    return UIDSet(
        study_instance_uid="1.2.3.4.5",
        series_instance_uid="1.2.3.4.5.6",
        sop_instance_uid="1.2.3.4.5.6.7",
        frame_of_reference_uid="1.2.3.4.5.6.8",
    )


class TestWriteUIDExtension:
    """Tests for write_uid_extension function."""

    def test_write_uid_extension_basic(self, temp_nifti_file, uid_set):
        """Test writing UID extension to NIfTI file."""
        write_uid_extension(temp_nifti_file, uid_set)

        # Verify extension was written
        img = nib.load(temp_nifti_file)
        assert len(img.header.extensions) == 1

        ext = img.header.extensions[0]
        assert ext.get_code() == EXTENSION_CODE

    def test_write_uid_extension_with_references(self, temp_nifti_file, uid_set):
        """Test writing UID extension with referenced UIDs."""
        refs = {
            "ReferencedSeriesInstanceUID": "1.2.3.4.5.100",
            "ReferencedFrameOfReferenceUID": "1.2.3.4.5.200",
        }

        write_uid_extension(temp_nifti_file, uid_set, referenced_uids=refs)

        # Read back and verify
        read_set, read_refs = read_uid_extension(temp_nifti_file)
        assert read_refs == refs

    def test_write_uid_extension_overwrite(self, temp_nifti_file, uid_set):
        """Test overwriting existing UID extension."""
        # Write first extension
        write_uid_extension(temp_nifti_file, uid_set)

        # Create new UID set and overwrite
        new_uid_set = UIDSet(
            study_instance_uid="9.8.7.6.5",
            series_instance_uid="9.8.7.6.5.4",
            sop_instance_uid="9.8.7.6.5.4.3",
        )

        write_uid_extension(temp_nifti_file, new_uid_set, overwrite=True)

        # Read back and verify new values
        read_set, _ = read_uid_extension(temp_nifti_file)
        assert read_set.sop_instance_uid == "9.8.7.6.5.4.3"

        # Verify only one extension exists
        img = nib.load(temp_nifti_file)
        assert len(img.header.extensions) == 1

    def test_write_uid_extension_no_overwrite_raises(self, temp_nifti_file, uid_set):
        """Test that overwrite=False raises when extension exists."""
        write_uid_extension(temp_nifti_file, uid_set)

        with pytest.raises(ValueError, match="already exists"):
            write_uid_extension(temp_nifti_file, uid_set, overwrite=False)


class TestReadUIDExtension:
    """Tests for read_uid_extension function."""

    def test_read_uid_extension_basic(self, temp_nifti_file, uid_set):
        """Test reading UID extension from NIfTI file."""
        write_uid_extension(temp_nifti_file, uid_set)

        read_set, refs = read_uid_extension(temp_nifti_file)

        assert read_set is not None
        assert read_set.study_instance_uid == uid_set.study_instance_uid
        assert read_set.series_instance_uid == uid_set.series_instance_uid
        assert read_set.sop_instance_uid == uid_set.sop_instance_uid
        assert read_set.frame_of_reference_uid == uid_set.frame_of_reference_uid

    def test_read_uid_extension_no_extension(self, temp_nifti_file):
        """Test reading from file with no UID extension."""
        read_set, refs = read_uid_extension(temp_nifti_file)

        assert read_set is None
        assert refs == {}

    def test_read_uid_extension_preserves_other_extensions(self, temp_nifti_file, uid_set):
        """Test that other extensions are preserved."""
        # Add a non-UID extension first
        img = nib.load(temp_nifti_file)
        other_ext = nib.nifti1.Nifti1Extension(4, b"other data")  # code 4
        img.header.extensions.append(other_ext)
        nib.save(img, temp_nifti_file)

        # Now write UID extension
        write_uid_extension(temp_nifti_file, uid_set)

        # Read back - should have both extensions
        img = nib.load(temp_nifti_file)
        assert len(img.header.extensions) == 2

        # UID should still be readable
        read_set, _ = read_uid_extension(temp_nifti_file)
        assert read_set is not None


class TestHasUIDExtension:
    """Tests for has_uid_extension function."""

    def test_has_uid_extension_true(self, temp_nifti_file, uid_set):
        """Test has_uid_extension returns True when extension exists."""
        write_uid_extension(temp_nifti_file, uid_set)
        assert has_uid_extension(temp_nifti_file) is True

    def test_has_uid_extension_false(self, temp_nifti_file):
        """Test has_uid_extension returns False when no extension."""
        assert has_uid_extension(temp_nifti_file) is False

    def test_has_uid_extension_nonexistent_file(self):
        """Test has_uid_extension returns False for nonexistent file."""
        assert has_uid_extension("/nonexistent/path/file.nii.gz") is False


class TestRemoveUIDExtension:
    """Tests for remove_uid_extension function."""

    def test_remove_uid_extension_success(self, temp_nifti_file, uid_set):
        """Test removing UID extension."""
        write_uid_extension(temp_nifti_file, uid_set)
        assert has_uid_extension(temp_nifti_file) is True

        result = remove_uid_extension(temp_nifti_file)

        assert result is True
        assert has_uid_extension(temp_nifti_file) is False

    def test_remove_uid_extension_no_extension(self, temp_nifti_file):
        """Test removing from file with no extension."""
        result = remove_uid_extension(temp_nifti_file)
        assert result is False

    def test_remove_uid_extension_preserves_other_extensions(self, temp_nifti_file, uid_set):
        """Test that removing UID extension preserves other extensions."""
        # Add another extension first
        img = nib.load(temp_nifti_file)
        other_ext = nib.nifti1.Nifti1Extension(4, b"keep this")
        img.header.extensions.append(other_ext)
        nib.save(img, temp_nifti_file)

        # Add UID extension
        write_uid_extension(temp_nifti_file, uid_set)

        # Verify we have 2 extensions
        img = nib.load(temp_nifti_file)
        assert len(img.header.extensions) == 2

        # Remove UID extension
        remove_uid_extension(temp_nifti_file)

        # Should have 1 extension remaining
        img = nib.load(temp_nifti_file)
        assert len(img.header.extensions) == 1
        assert img.header.extensions[0].get_code() == 4


class TestUIDExtensionRoundTrip:
    """Integration tests for roundtrip UID storage."""

    def test_full_roundtrip(self, temp_nifti_file):
        """Test complete write-read-modify-write cycle."""
        # Create initial UIDs
        uid_set = UIDSet.generate_new()
        refs = {"ReferencedSeriesInstanceUID": "1.2.3.999"}

        # Write
        write_uid_extension(temp_nifti_file, uid_set, referenced_uids=refs)

        # Read
        read_set, read_refs = read_uid_extension(temp_nifti_file)
        assert read_set.sop_instance_uid == uid_set.sop_instance_uid
        assert read_refs == refs

        # Modify and rewrite
        new_refs = {"ReferencedSeriesInstanceUID": "1.2.3.888"}
        write_uid_extension(temp_nifti_file, read_set, referenced_uids=new_refs)

        # Read again
        final_set, final_refs = read_uid_extension(temp_nifti_file)
        assert final_set.sop_instance_uid == uid_set.sop_instance_uid
        assert final_refs == new_refs

    def test_roundtrip_with_empty_frame_of_reference(self, temp_nifti_file):
        """Test roundtrip with UIDSet missing frame_of_reference_uid."""
        uid_set = UIDSet(
            study_instance_uid="1.2.3",
            series_instance_uid="1.2.3.4",
            sop_instance_uid="1.2.3.4.5",
            frame_of_reference_uid=None,
        )

        write_uid_extension(temp_nifti_file, uid_set)
        read_set, _ = read_uid_extension(temp_nifti_file)

        assert read_set.frame_of_reference_uid is None
        assert read_set.sop_instance_uid == "1.2.3.4.5"


def _write_legacy_uid_extension(nifti_path: Path, uid_set: UIDSet) -> None:
    """Write a UID extension the way files from before the marker rename carry it."""
    import json

    img = nib.load(nifti_path)
    payload = {"magic": "RTMLC_DICOM_UIDS_V1", "uid_set": uid_set.to_dict(), "referenced_uids": {}}
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    raw += b"\x00" * ((16 - len(raw) % 16) % 16)
    img.header.extensions.append(nib.nifti1.Nifti1Extension(EXTENSION_CODE, raw))
    nib.save(img, nifti_path)


def test_legacy_uid_marker_is_read(temp_nifti_file, uid_set):
    """A file written with the old marker name still yields its UIDs."""
    _write_legacy_uid_extension(temp_nifti_file, uid_set)

    assert has_uid_extension(temp_nifti_file)
    read_set, _ = read_uid_extension(temp_nifti_file)
    assert read_set == uid_set


def test_rewriting_legacy_uid_marker_replaces_it(temp_nifti_file, uid_set):
    """Rewriting the UIDs of a legacy file leaves one extension, under the current marker."""
    _write_legacy_uid_extension(temp_nifti_file, uid_set)

    write_uid_extension(temp_nifti_file, uid_set)

    contents = [
        ext.get_content()
        for ext in nib.load(temp_nifti_file).header.extensions
        if ext.get_code() == EXTENSION_CODE
    ]
    assert len(contents) == 1
    assert b"PYCONVERT_DICOM_UIDS_V1" in contents[0]
