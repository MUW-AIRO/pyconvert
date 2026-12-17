"""NIfTI UID storage utilities.

This module provides functions to store and retrieve DICOM UIDs in NIfTI files
using header extensions. UIDs are stored as JSON in extension code 0 (ignore).

Besides the UIDs, the payload can carry an optional ``object_info`` block describing which DICOM
object the file was written from (``Modality``; for RTDOSE also ``DoseSummationType`` and
``ReferencedBeamNumber``), so a reader can classify pipeline-written files without a filename
config. Files without it return ``{}`` from :func:`read_object_info`.

Example:
    # Write UIDs to a NIfTI file
    from pyconvert.uid.nifti import write_uid_extension, read_uid_extension
    from pyconvert.uid.set import UIDSet

    uid_set = UIDSet.generate_new()
    write_uid_extension("image.nii.gz", uid_set, {"ReferencedSeriesInstanceUID": "1.2.3"})

    # Read UIDs back
    uid_set, refs = read_uid_extension("image.nii.gz")
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, cast

import nibabel as nib

if TYPE_CHECKING:
    from pyconvert.uid.set import UIDSet

# Extension code 0 means "ignore" - safe for most tools but preserved by nibabel
EXTENSION_CODE = 0

# Magic string written into our UID extension payload.
UID_EXTENSION_MAGIC = "PYCONVERT_DICOM_UIDS_V1"

#: Magic strings recognised on read: the current one plus a legacy name found in older
#: exported files.
UID_EXTENSION_MAGICS = frozenset({UID_EXTENSION_MAGIC, "RTMLC_DICOM_UIDS_V1"})


def write_uid_extension(
    nifti_path: Path | str,
    uid_set: UIDSet,
    nifti_img: nib.Nifti1Image | None = None,
    referenced_uids: dict[str, str] | None = None,
    overwrite: bool = True,
    object_info: dict[str, object] | None = None,
) -> None:
    """Write UID information to a NIfTI file's header extension.

    Args: nifti_path: Path to the NIfTI file to save. uid_set: The UIDSet containing primary UIDs
    for this object. nifti_img: The NIfTI image object to modify. If None, the file will be loaded
    and modified in place. referenced_uids: Optional dict of referenced UIDs (e.g.,
    ReferencedSeriesInstanceUID). overwrite: If True, replace existing UID extension; if False,
    raise if exists. object_info: Optional description of the source DICOM object (e.g.
    ``{"Modality": "RTDOSE", "DoseSummationType": "BEAM", "ReferencedBeamNumber": 1}``); omitted
    from the payload when None.

    Raises:
        FileNotFoundError: If the NIfTI file doesn't exist.
        ValueError: If overwrite=False and a UID extension already exists.
    """

    if nifti_img is None:
        nifti_path = Path(nifti_path)
        nifti_img = cast(nib.Nifti1Image, nib.load(nifti_path))

    header = nifti_img.header

    # Build the JSON payload
    payload = {
        "magic": UID_EXTENSION_MAGIC,
        "uid_set": uid_set.to_dict(),
        "referenced_uids": referenced_uids or {},
    }
    if object_info is not None:
        payload["object_info"] = object_info

    # Encode as JSON bytes with padding for 16-byte alignment
    json_bytes = json.dumps(payload, indent=None, separators=(",", ":")).encode("utf-8")
    # Pad to 16-byte boundary (NIfTI extension requirement)
    padding_needed = (16 - (len(json_bytes) % 16)) % 16
    json_bytes = json_bytes + b"\x00" * padding_needed

    # Check for existing UID extension
    new_extensions = []

    # Iterate through existing extensions and keep those that are not our UID extension
    for ext in header.extensions:
        if ext.get_code() == EXTENSION_CODE:
            # Check if this is our UID extension
            try:
                content = ext.get_content()
                if isinstance(content, bytes):
                    content = content.decode("utf-8").rstrip("\x00")
                data = json.loads(content)
                if data.get("magic") in UID_EXTENSION_MAGICS:
                    if not overwrite:
                        raise ValueError(f"UID extension already exists in {nifti_path}.")
                    continue  # Skip this extension (we'll add updated one)
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass  # Not our extension, keep it
        new_extensions.append(ext)

    # Create new extension
    new_ext = nib.nifti1.Nifti1Extension(EXTENSION_CODE, json_bytes)
    new_extensions.append(new_ext)

    # Replace extensions
    header.extensions.clear()
    for ext in new_extensions:
        header.extensions.append(ext)

    # Save the modified image
    nib.save(nifti_img, nifti_path)


def read_uid_extension(nifti_path: Path | str) -> tuple[UIDSet | None, dict[str, str]]:
    """Read UID information from a NIfTI file's header extension.

    Args:
        nifti_path: Path to the NIfTI file to read.

    Returns:
        Tuple of (UIDSet or None, referenced_uids dict).
        Returns (None, {}) if no UID extension is found.

    Raises:
        FileNotFoundError: If the NIfTI file doesn't exist.
    """
    from pyconvert.uid.set import UIDSet

    nifti_path = Path(nifti_path)
    img = cast(nib.Nifti1Image, nib.load(nifti_path))
    header = img.header

    for ext in header.extensions:
        if ext.get_code() == EXTENSION_CODE:
            try:
                content = ext.get_content()
                if isinstance(content, bytes):
                    content = content.decode("utf-8").rstrip("\x00")
                data = json.loads(content)

                if data.get("magic") not in UID_EXTENSION_MAGICS:
                    continue

                uid_set = UIDSet.from_dict(data.get("uid_set", {}))
                referenced_uids = data.get("referenced_uids", {})
                return uid_set, referenced_uids

            except (json.JSONDecodeError, UnicodeDecodeError):
                continue

    return None, {}


def read_object_info(nifti_path: Path | str) -> dict[str, object]:
    """Read the ``object_info`` block of a NIfTI file's UID extension.

    Args:
        nifti_path: Path to the NIfTI file to read.

    Returns:
        dict: The stored object description (e.g. ``{"Modality": "CT"}``); ``{}`` if the file has
        no UID extension or the extension predates ``object_info``.

    Raises:
        FileNotFoundError: If the NIfTI file doesn't exist.
    """
    img = cast(nib.Nifti1Image, nib.load(Path(nifti_path)))
    for ext in img.header.extensions:
        if ext.get_code() != EXTENSION_CODE:
            continue
        try:
            content = ext.get_content()
            if isinstance(content, bytes):
                content = content.decode("utf-8").rstrip("\x00")
            data = json.loads(content)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if data.get("magic") in UID_EXTENSION_MAGICS:
            info = data.get("object_info") or {}
            return dict(info) if isinstance(info, dict) else {}
    return {}


def has_uid_extension(nifti_path: Path | str) -> bool:
    """Check if a NIfTI file has a UID extension.

    Args:
        nifti_path: Path to the NIfTI file to check.

    Returns:
        True if the file has a UID extension, False otherwise.
    """
    nifti_path = Path(nifti_path)

    try:
        img = cast(nib.Nifti1Image, nib.load(nifti_path))
    except FileNotFoundError:
        return False

    header = img.header

    for ext in header.extensions:
        if ext.get_code() == EXTENSION_CODE:
            try:
                content = ext.get_content()
                if isinstance(content, bytes):
                    content = content.decode("utf-8").rstrip("\x00")
                data = json.loads(content)
                if data.get("magic") in UID_EXTENSION_MAGICS:
                    return True
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue

    return False


def remove_uid_extension(nifti_path: Path | str) -> bool:
    """Remove the UID extension from a NIfTI file.

    Args:
        nifti_path: Path to the NIfTI file to modify.

    Returns:
        True if an extension was removed, False if none existed.
    """
    nifti_path = Path(nifti_path)
    img = cast(nib.Nifti1Image, nib.load(nifti_path))
    header = img.header

    new_extensions = []
    removed = False

    for ext in header.extensions:
        if ext.get_code() == EXTENSION_CODE:
            try:
                content = ext.get_content()
                if isinstance(content, bytes):
                    content = content.decode("utf-8").rstrip("\x00")
                data = json.loads(content)
                if data.get("magic") in UID_EXTENSION_MAGICS:
                    removed = True
                    continue
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass
        new_extensions.append(ext)

    if removed:
        header.extensions.clear()
        for ext in new_extensions:
            header.extensions.append(ext)
        nib.save(img, nifti_path)

    return removed
