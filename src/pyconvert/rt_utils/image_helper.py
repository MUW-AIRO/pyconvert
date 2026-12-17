import os
from enum import IntEnum

import cv2 as cv
import numpy as np
from pydicom import dcmread
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence

from pyconvert.rt_utils.utils import ROIData


def load_sorted_image_series(dicom_series_path: str, series_uid: str) -> list[Dataset]:
    """
    File contains helper methods for loading / formatting DICOM images and contours
    """

    series_data = load_dcm_images_from_path(dicom_series_path, series_uid)

    if len(series_data) == 0:
        raise Exception("No DICOM Images found in input path")

    # Sort slices in ascending order
    series_data.sort(key=get_slice_position, reverse=False)

    return series_data


def load_dcm_images_from_path(dicom_series_path: str, series_uid: str) -> list[Dataset]:
    """Recursively load all DICOM image files matching a given series UID from a directory.

    Args:
        dicom_series_path (str): Root directory to search for DICOM files.
        series_uid (str): SeriesInstanceUID to match against each file.

    Returns:
        List[Dataset]: Unsorted list of matching pydicom Datasets.
    """
    all_files = [
        os.path.join(root, file) for root, _, files in os.walk(dicom_series_path) for file in files
    ]
    if len(all_files) <= 1:
        series_data: list[Dataset] = []
        for file_path in all_files:
            try:
                ds = dcmread(file_path)
                if hasattr(ds, "pixel_array") and ds.SeriesInstanceUID == series_uid:
                    series_data.append(ds)
            except Exception:
                continue
        return series_data

    from concurrent.futures import ThreadPoolExecutor

    max_workers = min(32, (os.cpu_count() or 4) * 4, len(all_files))

    def _try_load(file_path: str) -> Dataset | None:
        try:
            ds = dcmread(file_path)
            if hasattr(ds, "pixel_array") and ds.SeriesInstanceUID == series_uid:
                return ds
        except Exception:
            pass
        return None

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = executor.map(_try_load, all_files)
        return [ds for ds in results if ds is not None]


def get_contours_coords(roi_data: ROIData, series_data):
    """Convert a binary mask to DICOM patient-space contour coordinates for each series slice.

    Args:
        roi_data (ROIData): ROI descriptor containing the mask and contour approximation settings.
        series_data: List of sorted pydicom Datasets representing the image series.

    Returns:
        list: Per-slice list of contours, where each contour is a flat list of (x, y, z) triplets
            in patient coordinates.
    """
    transformation_matrix = get_pixel_to_patient_transformation_matrix(series_data)

    series_contours: list = []
    for i, _series_slice in enumerate(series_data):
        mask_slice = roi_data.mask[:, :, i]

        # Do not add ROI's for blank slices
        if np.sum(mask_slice) == 0:
            series_contours.append([])
            continue

        # Create pin hole mask if specified
        if roi_data.use_pin_hole:
            mask_slice = create_pin_hole_mask(mask_slice, roi_data.approximate_contours)

        # Get contours from mask
        contours, _ = find_mask_contours(mask_slice, roi_data.approximate_contours)
        validate_contours(contours)

        # Format for DICOM
        formatted_contours = []
        for contour in contours:
            # Add z index
            contour = np.concatenate((np.array(contour), np.full((len(contour), 1), i)), axis=1)

            transformed_contour = apply_transformation_to_3d_points(contour, transformation_matrix)
            dicom_formatted_contour = np.ravel(transformed_contour).tolist()
            formatted_contours.append(dicom_formatted_contour)

        series_contours.append(formatted_contours)

    return series_contours


def find_mask_contours(mask: np.ndarray, approximate_contours: bool):
    """Find contour polygons in a 2-D binary mask using OpenCV.

    Args:
        mask (np.ndarray): 2-D binary mask to contour.
        approximate_contours (bool): If True, use CHAIN_APPROX_SIMPLE to compress straight edges.

    Returns:
        tuple: (contours, hierarchy) where contours is a list of [[x, y], ...] polygon point lists
            and hierarchy is the OpenCV contour hierarchy array.
    """
    approximation_method = cv.CHAIN_APPROX_SIMPLE if approximate_contours else cv.CHAIN_APPROX_NONE
    contours, hierarchy = cv.findContours(mask.astype(np.uint8), cv.RETR_TREE, approximation_method)
    # Open-CV returns contours as a tuple of ndarrays; reformat each into a flat list
    # of [x, y] point pairs.
    formatted_contours = [[[pos[0][0], pos[0][1]] for pos in contour] for contour in contours]
    # OpenCV collapses an isolated pixel (or a 1-pixel-wide sliver) to a 1- or 2-point contour,
    # which is a zero-area DICOM contour. Replace it with a small square around the same pixel(s)
    # so the contour is a closed polygon that re-rasterises to the same mask.
    formatted_contours = [
        _pixel_footprint_polygon(contour) if len(contour) < 3 else contour
        for contour in formatted_contours
    ]
    hierarchy = hierarchy[0]  # Format extra array out of data

    return formatted_contours, hierarchy


#: Half-width of the square used to replace a degenerate (point/line) contour, in pixels. It must
#: stay below 0.5 so that every corner rounds back to its own pixel centre on read-back
#: (``get_slice_mask_from_slice_contour_data`` rounds vertices before filling; a 0.5 corner would
#: round outward under round-half-to-even and inflate the pixel).
_PIXEL_POLYGON_HALF_WIDTH = 0.25


def _pixel_footprint_polygon(points: list) -> list:
    """Return a small closed square/rectangle enclosing a degenerate contour's pixel(s).

    OpenCV returns a single ``[x, y]`` point for an isolated foreground pixel (or two points for a
    one-pixel-wide sliver), which has no area. This replaces it with a 4-corner box that
    re-rasterises to the same pixel(s).

    The box is the inset bounding box of the points, so the round-trip is exact for a single
    pixel and for axis-aligned slivers. A diagonally touching pixel pair (which OpenCV compresses
    to two points) fills its 2x2 bounding box instead. One box is returned per source contour so
    the OpenCV hierarchy stays valid.

    Args:
        points: The degenerate contour's ``[x, y]`` points (1 or 2 of them, in pixel coordinates).

    Returns:
        list: A 4-point ``[[x, y], ...]`` polygon in pixel coordinates.
    """
    array = np.asarray(points, dtype="float64")
    x_min, y_min = array.min(axis=0) - _PIXEL_POLYGON_HALF_WIDTH
    x_max, y_max = array.max(axis=0) + _PIXEL_POLYGON_HALF_WIDTH
    return [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]]


def create_pin_hole_mask(mask: np.ndarray, approximate_contours: bool):
    """
    Creates masks with pin holes added to contour regions with holes.
    This is done so that a given region can be represented by a single contour.
    """

    contours, hierarchy = find_mask_contours(mask, approximate_contours)
    pin_hole_mask = mask.copy()

    # Iterate through the hierarchy, for child nodes, draw a line upwards from the first point
    for i, array in enumerate(hierarchy):
        parent_contour_index = array[Hierarchy.parent_node]
        if parent_contour_index == -1:
            continue  # Contour is not a child

        child_contour = contours[i]

        line_start = tuple(child_contour[0])

        pin_hole_mask = draw_line_upwards_from_point(pin_hole_mask, line_start, fill_value=0)
    return pin_hole_mask


def draw_line_upwards_from_point(mask: np.ndarray, start, fill_value: int) -> np.ndarray:
    """Draw a vertical line upward from a point until a pixel with fill_value is reached.

    Args:
        mask (np.ndarray): 2-D mask to draw on.
        start: (x, y) starting coordinate (OpenCV convention).
        fill_value (int): Pixel value to draw and to stop at when already present.

    Returns:
        np.ndarray: Boolean mask with the pin-hole line applied.
    """
    line_width = 2
    end = (start[0], start[1] - 1)
    mask = mask.astype(np.uint8)  # Type that OpenCV expects
    # Draw one point at a time until we hit a point that already has the desired value
    while mask[end] != fill_value:
        cv.line(mask, start, end, fill_value, line_width)

        # Update start and end to the next positions
        start = end
        end = (start[0], start[1] - line_width)
    return mask.astype(bool)


def validate_contours(contours: list):
    """Raise an exception if the contour list is empty.

    Args:
        contours (list): List of contour polygons returned by find_mask_contours.

    Raises:
        Exception: If contours is empty, indicating no contour was found in a non-empty mask.
    """
    if len(contours) == 0:
        raise Exception(
            "Unable to find contour in non empty mask, please check your mask formatting"
        )


def get_pixel_to_patient_transformation_matrix(series_data):
    """
    https://nipy.org/nibabel/dicom/dicom_orientation.html
    """

    first_slice = series_data[0]

    offset = np.array(first_slice.ImagePositionPatient)
    row_spacing, column_spacing = first_slice.PixelSpacing
    slice_spacing = get_spacing_between_slices(series_data)
    row_direction, column_direction, slice_direction = get_slice_directions(first_slice)

    mat = np.identity(4, dtype=np.float32)
    # The following might appear counter-intuitive, i.e. multiplying the row direction with the column spacing and vice-versa  # noqa: E501
    # But is the correct way to create the transformation matrix, see https://nipy.org/nibabel/dicom/dicom_orientation.html
    mat[:3, 0] = row_direction * column_spacing
    mat[:3, 1] = column_direction * row_spacing
    mat[:3, 2] = slice_direction * slice_spacing
    mat[:3, 3] = offset

    return mat


def get_patient_to_pixel_transformation_matrix(series_data):
    """Compute the 4x4 affine matrix that maps patient (mm) coordinates to pixel indices.

    Args:
        series_data: List of sorted pydicom Datasets representing the image series.

    Returns:
        np.ndarray: 4x4 float32 inverse-affine transformation matrix.
    """
    first_slice = series_data[0]

    offset = np.array(first_slice.ImagePositionPatient)
    row_spacing, column_spacing = first_slice.PixelSpacing
    slice_spacing = get_spacing_between_slices(series_data)
    row_direction, column_direction, slice_direction = get_slice_directions(first_slice)

    # M = [ rotation&scaling   translation ]
    #     [        0                1      ]
    #
    # inv(M) = [ inv(rotation&scaling)   -inv(rotation&scaling) * translation ]
    #          [          0                                1                  ]

    # The following might appear counter-intuitive, i.e. dividing the row direction with the column spacing and vice-versa  # noqa: E501
    # But is the correct way to create the inverse transformation matrix, see https://nipy.org/nibabel/dicom/dicom_orientation.html
    linear = np.identity(3, dtype=np.float32)
    linear[0, :3] = row_direction / column_spacing
    linear[1, :3] = column_direction / row_spacing
    linear[2, :3] = slice_direction / slice_spacing

    mat = np.identity(4, dtype=np.float32)
    mat[:3, :3] = linear
    mat[:3, 3] = offset.dot(-linear.T)

    return mat


def apply_transformation_to_3d_points(points: np.ndarray, transformation_matrix: np.ndarray):
    """
    * Augment each point with a '1' as the fourth coordinate to allow translation
    * Multiply by a 4x4 transformation matrix
    * Throw away added '1's
    """
    vec = np.concatenate((points, np.ones((points.shape[0], 1))), axis=1)
    return vec.dot(transformation_matrix.T)[:, :3]


def get_slice_position(series_slice: Dataset):
    """Return the scalar position of a slice along its normal direction.

    Args:
        series_slice (Dataset): A pydicom Dataset representing one image slice.

    Returns:
        float: Dot product of the slice direction and its ImagePositionPatient.
    """
    _, _, slice_direction = get_slice_directions(series_slice)
    return np.dot(slice_direction, series_slice.ImagePositionPatient)


def get_slice_directions(series_slice: Dataset):
    """Extract row, column, and slice unit direction vectors from a DICOM image slice.

    Args:
        series_slice (Dataset): A pydicom Dataset with an ImageOrientationPatient attribute.

    Returns:
        tuple: (row_direction, column_direction, slice_direction) as float32 unit vectors.

    Raises:
        Exception: If the orientation vectors are not orthonormal within tolerance.
    """
    orientation = series_slice.ImageOrientationPatient
    row_direction = np.array(orientation[:3])
    column_direction = np.array(orientation[3:])
    slice_direction = np.cross(row_direction, column_direction)

    if not np.allclose(np.dot(row_direction, column_direction), 0.0, atol=1e-3) or not np.allclose(
        np.linalg.norm(slice_direction), 1.0, atol=1e-3
    ):
        raise Exception("Invalid Image Orientation (Patient) attribute")

    return row_direction, column_direction, slice_direction


def get_spacing_between_slices(series_data):
    """Compute the uniform spacing between consecutive slices in a sorted series.

    Args:
        series_data: List of sorted pydicom Datasets representing the image series.

    Returns:
        float: Spacing in mm between adjacent slices, or 1.0 for single-slice series.
    """
    if len(series_data) > 1:
        first = get_slice_position(series_data[0])
        last = get_slice_position(series_data[-1])
        return (last - first) / (len(series_data) - 1)

    # Return nonzero value for one slice just to make the transformation matrix invertible
    return 1.0


def create_series_mask_from_contour_sequence(series_data, contour_sequence: Sequence):
    """Convert a DICOM ContourSequence into a 3-D boolean mask aligned to the image series.

    Args:
        series_data: List of sorted pydicom Datasets representing the image series.
        contour_sequence (Sequence): DICOM ContourSequence from an ROIContour item.

    Returns:
        np.ndarray: Boolean array of shape (columns, rows, slices).
    """
    mask = create_empty_series_mask(series_data)
    transformation_matrix = get_patient_to_pixel_transformation_matrix(series_data)

    contour_by_sop = index_contour_data_by_slice(contour_sequence)

    # Iterate through each slice of the series, If it is a part of the contour, add the contour mask
    for i, series_slice in enumerate(series_data):
        slice_contour_data = contour_by_sop.get(str(series_slice.SOPInstanceUID))
        if slice_contour_data:
            mask[:, :, i] = get_slice_mask_from_slice_contour_data(
                series_slice, slice_contour_data, transformation_matrix
            )
    return mask


def index_contour_data_by_slice(contour_sequence: Sequence) -> dict[str, list]:
    """Index all ContourData arrays in a ContourSequence by ReferencedSOPInstanceUID in one pass.

    Preserves the exact per-slice order of :func:`get_slice_contour_data` (contour order, then
    ``ContourImageSequence`` order).

    Args:
        contour_sequence (Sequence): DICOM ContourSequence from an ROIContour item.

    Returns:
        dict[str, list]: Mapping of ReferencedSOPInstanceUID -> list of ContourData arrays.
    """
    contour_by_sop: dict[str, list] = {}
    for contour in contour_sequence:
        contour_images = getattr(contour, "ContourImageSequence", None)
        if contour_images:
            for contour_image in contour_images:
                sop = getattr(contour_image, "ReferencedSOPInstanceUID", None)
                if sop:
                    contour_by_sop.setdefault(str(sop), []).append(contour.ContourData)
    return contour_by_sop


def get_slice_contour_data(series_slice: Dataset, contour_sequence: Sequence):
    """Collect all ContourData arrays from a ContourSequence that reference a given slice.

    Args:
        series_slice (Dataset): The image slice whose SOPInstanceUID is matched.
        contour_sequence (Sequence): DICOM ContourSequence to search.

    Returns:
        list: List of ContourData arrays (flat triplet lists) for the given slice.
    """
    slice_contour_data = []

    # Traverse through sequence data and get all contour data pertaining to the given slice
    for contour in contour_sequence:
        for contour_image in contour.ContourImageSequence:
            if contour_image.ReferencedSOPInstanceUID == series_slice.SOPInstanceUID:
                slice_contour_data.append(contour.ContourData)

    return slice_contour_data


def get_slice_mask_from_slice_contour_data(
    series_slice: Dataset, slice_contour_data, transformation_matrix: np.ndarray
):
    """Rasterize per-slice contour data into a 2-D boolean pixel mask.

    Args:
        series_slice (Dataset): The DICOM image slice providing pixel dimensions.
        slice_contour_data: List of flat patient-coordinate contour arrays for this slice.
        transformation_matrix (np.ndarray): 4x4 patient-to-pixel transformation matrix.

    Returns:
        np.ndarray: Boolean mask of shape (columns, rows) with True inside contoured regions.
    """
    # Go through all contours in a slice, create polygons in correct space and with a correct format
    # and append to polygons array (appropriate for fillPoly)
    polygons = []
    for contour_coords in slice_contour_data:
        reshaped_contour_data = np.reshape(contour_coords, [len(contour_coords) // 3, 3])
        translated_contour_data = apply_transformation_to_3d_points(
            reshaped_contour_data, transformation_matrix
        )
        polygon = [np.around([translated_contour_data[:, :2]]).astype(np.int32)]
        polygon_arr = np.array(polygon).squeeze()
        polygons.append(polygon_arr)
    slice_mask = create_empty_slice_mask(series_slice).astype(np.uint8)
    # cv.fillPoly expects polygons in (y, x) format
    cv.fillPoly(img=slice_mask, pts=polygons, color=1)
    # Flip back to (x, y) format
    slice_mask = np.transpose(slice_mask, (1, 0))
    return slice_mask


def create_empty_series_mask(series_data):
    """Create a zero-filled boolean mask for an entire image series.

    Args:
        series_data: List of pydicom Datasets representing the image series.

    Returns:
        np.ndarray: Boolean array of shape (rows, columns, slices) initialized to False.
    """
    ref_dicom_image = series_data[0]
    # Initialize with (y, x, z) as this is what cv.fillPoly expects
    mask_dims = (
        int(ref_dicom_image.Rows),
        int(ref_dicom_image.Columns),
        len(series_data),
    )
    mask = np.zeros(mask_dims).astype(bool)
    return mask


def create_empty_slice_mask(series_slice):
    """Create a zero-filled boolean mask for a single image slice.

    Args:
        series_slice: A pydicom Dataset representing one image slice.

    Returns:
        np.ndarray: Boolean array of shape (rows, columns) initialized to False.
    """
    # Initialize with (y, x) as this is what cv.fillPoly expects
    mask_dims = (int(series_slice.Rows), int(series_slice.Columns))
    mask = np.zeros(mask_dims).astype(bool)
    return mask


class Hierarchy(IntEnum):
    """
    Enum class for what the positions in the OpenCV hierarchy array mean
    """

    next_node = 0
    previous_node = 1
    first_child = 2
    parent_node = 3
