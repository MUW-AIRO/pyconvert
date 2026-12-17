"""
Geometry utilities for medical image preprocessing.

This module provides shared geometry calculations used across CT, Dose,
and StructureSet handlers for coordinate transformations.

Functions:
    compute_voxel_origin: Calculate the pixel origin for a grid centered on an isocenter.
    create_nifti_affine: Create a NIfTI affine matrix with LPH+ to RAH+ conversion.
    nifti_affine_to_lps: Inverse of create_nifti_affine - NIfTI affine back to LPS geometry.
    validate_axial_orientation: Reject non-axial ImageOrientationPatient data.
    validate_series_slices: Reject a series whose slices do not share one in-plane grid.
    compute_uniform_slice_spacing: Slice spacing of a series, rejecting gaps.
"""

import numpy as np

__all__ = [
    "compute_uniform_slice_spacing",
    "compute_voxel_origin",
    "create_nifti_affine",
    "nifti_affine_to_lps",
    "validate_axial_orientation",
    "validate_series_slices",
]

# Direction cosines for a standard axial acquisition (row = patient X, column = patient Y).
_AXIAL_IMAGE_ORIENTATION_PATIENT = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])

# Largest difference (mm) between the PixelSpacing of two slices of one series: decimal
# rounding of the written values only.
_PIXEL_SPACING_ATOL_MM = 1e-3
# Largest in-plane (x, y) offset between the ImagePositionPatient of two slices of one
# series, as a fraction of the pixel spacing. A tilted gantry shifts the slices by
# millimetres; decimal rounding stays far below 1 % of a pixel.
_IN_PLANE_ORIGIN_RTOL = 0.01

# Largest deviation of a single slice gap from the mean slice spacing, as a fraction
# of that spacing, still accepted as uniform. A missing slice deviates by about one
# full spacing; the decimal rounding of slice positions written by scanners and
# planning systems stays far below this.
_SLICE_SPACING_RTOL = 0.1


def validate_axial_orientation(
    image_orientation_patient,
    context: str = "",
    atol: float = 1e-3,
) -> None:
    """
    Validate that ImageOrientationPatient describes a standard axial (identity) orientation.

    GridData/TransformGrid assumes each voxel axis is aligned with a patient axis, while
    RTSTRUCT mask burning (rt_utils) uses the true direction vectors. For a tilted or
    oblique series the masks and the CT/dose grids would therefore be misaligned, so such
    data is rejected until the resampling supports a full direction matrix.

    Args:
        image_orientation_patient: The 6-element DICOM ImageOrientationPatient direction cosines.
        context (str): Description used in the error message to identify the offending object
            (e.g. a UID or file path).
        atol (float): Absolute tolerance for comparing direction cosines to the axial case.

    Raises:
        ValueError: If the orientation is not axis-aligned within tolerance.
    """
    actual = np.asarray(image_orientation_patient, dtype="float64")
    if not np.allclose(actual, _AXIAL_IMAGE_ORIENTATION_PATIENT, atol=atol):
        where = f" for {context}" if context else ""
        raise ValueError(
            f"Non-axial ImageOrientationPatient {actual.tolist()} detected{where}. "
            "This pipeline only supports axis-aligned (e.g. HFS axial) acquisitions - "
            "gantry-tilted or oblique series are not supported by the resampling pipeline "
            "and would silently misalign image/dose data relative to structure masks."
        )


def validate_series_slices(slices, context: str = "") -> None:
    """Raise unless every slice of an image series lies on the first slice's in-plane grid.

    A series is stacked into one volume whose orientation, in-plane origin, pixel spacing
    and matrix size are taken from the first slice, so every slice must match them.

    Args:
        slices: The DICOM datasets of the series, in stacking order.
        context (str): Description used in the error message (e.g. the series UID).

    Raises:
        ValueError: If a slice is not axial (see ``validate_axial_orientation``), or differs
            from the first slice in Rows / Columns, in PixelSpacing (beyond
            ``_PIXEL_SPACING_ATOL_MM``), or in the x / y of ImagePositionPatient (beyond
            ``_IN_PLANE_ORIGIN_RTOL`` of the pixel spacing). The message names the slice,
            the attribute and both values.
    """
    where = f" in {context}" if context else ""
    if not slices:
        return
    first = slices[0]
    first_spacing = np.asarray(first.PixelSpacing, dtype="float64")
    first_origin = np.asarray(first.ImagePositionPatient, dtype="float64")[:2]
    origin_atol = _IN_PLANE_ORIGIN_RTOL * float(np.min(np.abs(first_spacing)))

    def differs(index: int, attribute: str, value, reference) -> ValueError:
        return ValueError(
            f"Slice {index}{where} differs from slice 0 in {attribute}: {value} instead of "
            f"{reference}. A series is stacked on the first slice's grid, so this slice would "
            "be misplaced without any error."
        )

    for index, dcm_slice in enumerate(slices):
        validate_axial_orientation(
            dcm_slice.ImageOrientationPatient, context=f"slice {index}{where}"
        )
        if index == 0:
            continue
        for keyword in ("Rows", "Columns"):
            value = getattr(dcm_slice, keyword, None)
            reference = getattr(first, keyword, None)
            if value != reference:
                raise differs(index, keyword, value, reference)
        spacing = np.asarray(dcm_slice.PixelSpacing, dtype="float64")
        if spacing.shape != first_spacing.shape or not np.allclose(
            spacing, first_spacing, rtol=0.0, atol=_PIXEL_SPACING_ATOL_MM
        ):
            raise differs(index, "PixelSpacing", spacing.tolist(), first_spacing.tolist())
        origin = np.asarray(dcm_slice.ImagePositionPatient, dtype="float64")[:2]
        if not np.allclose(origin, first_origin, rtol=0.0, atol=origin_atol):
            raise differs(
                index,
                "the in-plane position (x, y of ImagePositionPatient)",
                origin.tolist(),
                first_origin.tolist(),
            )


def compute_uniform_slice_spacing(
    slice_positions,
    context: str = "",
    rtol: float = _SLICE_SPACING_RTOL,
) -> float:
    """
    Compute the slice spacing of a sorted series and reject non-uniform stacks.

    The spacing is the mean over the whole stack, ``(last - first) / (n - 1)``, not the
    gap between the first two slices: slice positions are written with limited decimals,
    and a rounding error in a single gap would otherwise be multiplied by the slice count.

    GridData/TransformGrid uses one voxel size per axis, so a series with a missing
    slice, duplicated slices or variable spacing cannot be represented and is rejected.

    Args:
        slice_positions: The slice positions along the stacking axis in mm (e.g. the z
            component of each ImagePositionPatient), in stacking order.
        context (str): Description used in the error message to identify the offending
            object (e.g. a UID or file path).
        rtol (float): Largest accepted deviation of any single gap from the mean spacing,
            as a fraction of the mean spacing.

    Returns:
        float: The signed mean slice spacing in mm (negative for a descending stack).

    Raises:
        ValueError: If fewer than two positions are given, if positions are duplicated or
            out of order, or if any gap deviates from the mean spacing by more than
            ``rtol`` times that spacing.
    """
    positions = np.asarray(slice_positions, dtype="float64")
    where = f" for {context}" if context else ""
    if positions.ndim != 1 or positions.size < 2:
        raise ValueError(f"Need at least 2 slice positions to compute a slice spacing{where}.")

    spacing = float((positions[-1] - positions[0]) / (positions.size - 1))
    gaps = np.diff(positions)
    if spacing == 0.0 or np.any(gaps * np.sign(spacing) <= 0.0):
        raise ValueError(
            f"Duplicate or out-of-order slice positions detected{where}. "
            "Every slice must lie strictly beyond the previous one along the stacking axis."
        )

    deviation = np.abs(gaps - spacing)
    worst = int(np.argmax(deviation))
    if deviation[worst] > rtol * abs(spacing):
        raise ValueError(
            f"Non-uniform slice spacing detected{where}: the gap between slices {worst} and "
            f"{worst + 1} is {gaps[worst]:.4f} mm but the mean spacing over {positions.size} "
            f"slices is {spacing:.4f} mm (tolerance {rtol:.0%} of the spacing). A slice is "
            "probably missing. This pipeline assumes one uniform spacing per series and "
            "would silently misplace every slice beyond the gap."
        )
    return spacing


def compute_voxel_origin(
    isocenter: np.ndarray,
    volume_size: np.ndarray,
    voxel_size: np.ndarray,
) -> np.ndarray:
    """
    Calculate the pixel origin for a grid centered on an isocenter.

    Both the DICOM standard and SimpleITK define the image position as the location
    of the center of the first voxel. Thus, for even voxel counts, we need to adjust
    the origin by half a voxel spacing to put the isocenter at the geometric center
    (between voxels). For dimensions with odd voxel counts, there is a central voxel.

    Args:
        isocenter (np.ndarray): The isocenter coordinates (x, y, z) in mm.
        volume_size (np.ndarray): Number of voxels in each dimension (x, y, z).
        voxel_size (np.ndarray): Size of each voxel in the volume in mm.

    Returns:
        np.ndarray: The pixel origin coordinates (x, y, z) in mm.
    """
    extents = voxel_size * (volume_size - 1)
    voxel_origin = isocenter - extents / 2.0

    return voxel_origin


def create_nifti_affine(
    voxel_size: np.ndarray,
    voxel_origin: np.ndarray,
) -> np.ndarray:
    """
    Create a NIfTI affine matrix with LPH+ to RAH+ coordinate conversion.

    DICOM uses LPH+ (Left-Posterior-Head positive) coordinate system,
    while NIfTI convention uses RAS+ (Right-Anterior-Superior positive).
    This function creates an affine that flips X and Y axes accordingly.

    Args:
        voxel_size (np.ndarray): Size of each voxel in the volume in mm.
        voxel_origin (np.ndarray): The pixel origin coordinates (x, y, z) in mm.

    Returns:
        np.ndarray: 4x4 affine transformation matrix.
    """
    affine = np.eye(4)

    # LPH+ to RAH+ conversion: flip X and Y axes
    affine[0, 0] = -voxel_size[0]  # Flip X direction
    affine[1, 1] = -voxel_size[1]  # Flip Y direction
    affine[2, 2] = voxel_size[2]  # Keep Z direction

    affine[0, 3] = -voxel_origin[0]  # Flip X origin
    affine[1, 3] = -voxel_origin[1]  # Flip Y origin
    affine[2, 3] = voxel_origin[2]  # Keep Z origin

    return affine


def nifti_affine_to_lps(
    affine: np.ndarray, shape: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """Convert a NIfTI (RAH+) affine back to the pipeline's DICOM (LPH+) geometry.

    The inverse of :func:`create_nifti_affine`: NIfTI stores voxel->RAS coordinates, while every
    handler works in DICOM's LPS with positive voxel sizes (as loaded from DICOM). The X and Y rows
    are negated back to LPS. An axis that still runs in the negative direction afterwards (NIfTI
    written by other software that stores that axis reversed) is reported in ``flip_axes``: the
    caller flips the data along it, and the returned voxel size and origin already describe the
    flipped data, so its first voxel is again the one at the lowest LPS coordinate.

    Args:
        affine (np.ndarray): 4x4 NIfTI voxel-to-RAS affine.
        shape (tuple[int, ...]): Data shape (at least 3 dimensions), used to move the origin to
            the other end of a flipped axis.

    Returns:
        tuple: ``(voxel_size, origin, flip_axes)`` - positive voxel sizes in mm, the LPS position
        (mm) of voxel (0, 0, 0) after flipping, and the axes the data must be flipped along.

    Raises:
        ValueError: If the affine is not axis-aligned (oblique NIfTI is not supported).
    """
    lps = np.diag([-1.0, -1.0, 1.0, 1.0]) @ np.asarray(affine, dtype="float64")
    linear = lps[:3, :3]
    if not np.allclose(linear, np.diag(np.diag(linear)), atol=1e-6):
        raise ValueError(f"Only axis-aligned NIfTI affines are supported, got:\n{affine}")

    voxel_size = np.diag(linear).copy()
    origin = lps[:3, 3].copy()
    flip_axes: list[int] = []
    for axis in range(3):
        if voxel_size[axis] < 0:
            origin[axis] += (shape[axis] - 1) * voxel_size[axis]
            voxel_size[axis] = -voxel_size[axis]
            flip_axes.append(axis)
    return voxel_size, origin, tuple(flip_axes)
