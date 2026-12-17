"""NIfTI ROI-metadata storage utilities.

Stores and retrieves an ROI's discrete semantics - its ``number`` (ROINumber) and
``name`` - in a NIfTI header extension, so a structure mask written by the pipeline
carries its identity forward and round-trips losslessly.

This mirrors :mod:`pyconvert.uid.nifti` but uses a separate extension: DICOM UIDs
(``PYCONVERT_DICOM_UIDS_V1``, extension code 0) and ROI number/name
(``PYCONVERT_ROI_META_V1``, extension code 6). A mask may carry both; the helpers
here only touch the ROI-meta extension and leave the UID extension intact.

A header present on read is authoritative; otherwise the caller assigns a number.
The extension is only written on pipeline NIfTI output, never into a user's input
file.

Example:
    from pyconvert.utils.nifti_roi_meta import write_roi_meta_extension, read_roi_meta_extension

    write_roi_meta_extension("mask_PTV.nii.gz", number=3, name="PTV")
    number, name = read_roi_meta_extension("mask_PTV.nii.gz")  # (3, "PTV")
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import nibabel as nib

# Extension code 6 ("comment"), distinct from the UID payload's code 0. nibabel
# preserves the raw bytes regardless of code.
ROI_META_EXTENSION_CODE = 6

# Magic string written into our ROI-metadata extension payload.
ROI_META_EXTENSION_MAGIC = "PYCONVERT_ROI_META_V1"

#: Magic strings recognised on read: the current one plus a legacy name found in older
#: exported files.
ROI_META_EXTENSION_MAGICS = frozenset({ROI_META_EXTENSION_MAGIC, "RTMLC_ROI_META_V1"})


def _decode_content(ext: nib.nifti1.Nifti1Extension) -> dict | None:
    """Decode one extension's JSON payload if it is our ROI-meta extension.

    Args:
        ext: A NIfTI header extension.

    Returns:
        The decoded payload dict if ``ext`` is our ROI-meta extension, else None.
    """
    if ext.get_code() != ROI_META_EXTENSION_CODE:
        return None
    raw = ext.get_content()
    text = raw.decode("utf-8").rstrip("\x00") if isinstance(raw, bytes) else raw
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict) or data.get("magic") not in ROI_META_EXTENSION_MAGICS:
        return None
    return data


def write_roi_meta_extension(
    nifti_path: Path | str,
    number: int | None,
    name: str | None,
    nifti_img: nib.Nifti1Image | None = None,
    overwrite: bool = True,
    material: str | None = None,
    physical_properties: dict | None = None,
    roi_type: str | None = None,
) -> None:
    """Write an ROI's number/name and optional material to a NIfTI file's header extension.

    Preserves any other extensions (including a ``PYCONVERT_DICOM_UIDS_V1`` UID
    extension) untouched.

    Args:
        nifti_path: Path to the NIfTI file to save.
        number: The ROI number (ROINumber) to store. May be None.
        name: The ROI name to store. May be None.
        nifti_img: The in-memory image to modify. If None, the file is loaded and
            modified in place.
        overwrite: If True, replace an existing ROI-meta extension; if False, raise
            if one already exists.
        material: The ROI material (e.g. "Water") to store. May be None.
        physical_properties: Physical properties dict to store. May be None.
        roi_type: The RTROIInterpretedType (e.g. "PTV", "ORGAN") to store. May be None.

    Raises:
        FileNotFoundError: If the NIfTI file does not exist.
        ValueError: If overwrite=False and an ROI-meta extension already exists.
    """
    if nifti_img is None:
        nifti_path = Path(nifti_path)
        nifti_img = cast(nib.Nifti1Image, nib.load(nifti_path))

    header = nifti_img.header

    payload: dict = {
        "magic": ROI_META_EXTENSION_MAGIC,
        "number": number,
        "name": name,
    }
    if material is not None:
        payload["material"] = material
    if physical_properties is not None:
        payload["physical_properties"] = physical_properties
    if roi_type is not None:
        payload["roi_type"] = roi_type
    json_bytes = json.dumps(payload, indent=None, separators=(",", ":")).encode("utf-8")
    # Pad to a 16-byte boundary (NIfTI extension requirement).
    padding_needed = (16 - (len(json_bytes) % 16)) % 16
    json_bytes = json_bytes + b"\x00" * padding_needed

    # Keep every extension that is not our ROI-meta extension.
    new_extensions = []
    for ext in header.extensions:
        if _decode_content(ext) is not None:
            if not overwrite:
                raise ValueError(f"ROI-meta extension already exists in {nifti_path}.")
            continue  # Drop the old ROI-meta extension; we re-add an updated one.
        new_extensions.append(ext)

    new_extensions.append(nib.nifti1.Nifti1Extension(ROI_META_EXTENSION_CODE, json_bytes))

    header.extensions.clear()
    for ext in new_extensions:
        header.extensions.append(ext)

    nib.save(nifti_img, nifti_path)


def read_roi_meta_dict(nifti_path: Path | str) -> dict:
    """Read the full decoded ROI-meta payload dictionary from a NIfTI file's header extension.

    Args:
        nifti_path: Path to the NIfTI file to read.

    Returns:
        dict: The decoded payload dict, or an empty dict if no ROI-meta extension exists.

    Raises:
        FileNotFoundError: If the NIfTI file does not exist.
    """
    nifti_path = Path(nifti_path)
    img = cast(nib.Nifti1Image, nib.load(nifti_path))
    header = getattr(img, "header", None)
    if header is None:
        return {}

    for ext in getattr(header, "extensions", []):
        data = _decode_content(ext)
        if data is not None:
            return data

    return {}


def read_roi_meta_extension(nifti_path: Path | str) -> tuple[int | None, str | None]:
    """Read an ROI's number/name from a NIfTI file's header extension.

    Args:
        nifti_path: Path to the NIfTI file to read.

    Returns:
        Tuple ``(number, name)``; ``(None, None)`` if no ROI-meta extension exists.

    Raises:
        FileNotFoundError: If the NIfTI file does not exist.
    """
    data = read_roi_meta_dict(nifti_path)
    if data:
        number = data.get("number")
        return (int(number) if number is not None else None), data.get("name")

    return None, None


def has_roi_meta_extension(nifti_path: Path | str) -> bool:
    """Check whether a NIfTI file carries an ROI-meta extension.

    Args:
        nifti_path: Path to the NIfTI file to check.

    Returns:
        True if the file has an ROI-meta extension, False otherwise (including a
        missing file).
    """
    nifti_path = Path(nifti_path)
    try:
        img = cast(nib.Nifti1Image, nib.load(nifti_path))
    except FileNotFoundError:
        return False

    return any(_decode_content(ext) is not None for ext in img.header.extensions)


def remove_roi_meta_extension(nifti_path: Path | str) -> bool:
    """Remove the ROI-meta extension from a NIfTI file.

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
        if _decode_content(ext) is not None:
            removed = True
            continue
        new_extensions.append(ext)

    if removed:
        header.extensions.clear()
        for ext in new_extensions:
            header.extensions.append(ext)
        nib.save(img, nifti_path)

    return removed
