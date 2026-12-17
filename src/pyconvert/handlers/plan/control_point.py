"""
ControlPoint module for handling and interpolating DICOM RT Plan control points.

This module defines the ControlPoint class and its subclasses for representing, processing, and
interpolating control points from DICOM RT Plan beam sequences. It provides functionality for
extracting device positions (MLC, jaws), generating binary images of leaf and jaw openings for
visual analysis, and creating interpolated or inactive control points for uniform angular sampling
or neural network input.

Classes:
  - ControlPoint: Represents a single DICOM RT Plan control point and extracts device positions.
  - CPInactive: Represents an inactive control point with default or zeroed positions.
  - CPInterpolator: Interpolates between two control points to create a new one at a specified
      angle.
  - NN_ControlPoint: Represents a control point for neural network input, using tensors for leaf and
      jaw positions.

Typical usage example::

    cp = ControlPoint.from_dicom(CPInstance, PrevCPInstance)
    mlc_image = cp.get_image()
    jaw_image = cp.get_jaw_image()
    interpolated_cp = interpolate_control_point(angle_out, cp1, cp2, angle_before, angle_after)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from pydicom.dataset import FileDataset

from pyconvert.constants import JAW_ASYMX, JAW_ASYMY, JAW_X, JAW_Y

__all__ = ["ControlPoint", "interpolate_control_point", "leaf_row_edges"]

logger = logging.getLogger(__name__)

IMG_RES = (5, 400)  # Image resolution in pixels (height per leaf, width) for MLC images

# Set once the "equal leaf widths assumed" warning has been logged (one per process).
_equal_rows_warning_logged = False


def leaf_row_edges(
    num_leaf_pairs: int, rows_per_leaf: int, leaf_boundaries: Any | None = None
) -> np.ndarray:
    """Return the image-row edges of every leaf pair of a beam's-eye-view image.

    The image has one pixel per mm and its middle row lies on the beam axis. With the
    collimator's leaf position boundaries (mm at the isocentre plane, one more than the
    number of leaf pairs) leaf ``i`` occupies the rows between boundary ``i`` and ``i + 1``,
    so leaves of unequal width get their real height and position. The edges are rounded to
    whole rows cumulatively, so the rows tile without gaps and the total extent is exact
    (a 2.5 mm leaf alternates between 2 and 3 rows).

    Without boundaries every leaf gets ``rows_per_leaf`` rows. That is only a geometric image
    for a bank of equally wide leaves of exactly that width, centred on the axis.

    Args:
        num_leaf_pairs (int): Number of leaf pairs.
        rows_per_leaf (int): Rows per leaf when no boundaries are given.
        leaf_boundaries (Any | None): The ``num_leaf_pairs + 1`` leaf position boundaries in mm,
            ascending, or None.

    Returns:
        np.ndarray: ``num_leaf_pairs + 2`` integers: the ``num_leaf_pairs + 1`` row edges
        followed by the image height. Leaf ``i`` covers rows ``edges[i]:edges[i + 1]``.

    Raises:
        ValueError: If the boundaries are not ``num_leaf_pairs + 1`` finite, strictly ascending
            numbers.
    """
    if leaf_boundaries is None:
        edges = np.arange(num_leaf_pairs + 1, dtype=int) * int(rows_per_leaf)
        return np.append(edges, edges[-1])
    boundaries = np.asarray(leaf_boundaries, dtype=float).reshape(-1)
    if boundaries.size != num_leaf_pairs + 1:
        raise ValueError(
            f"{num_leaf_pairs} leaf pairs need {num_leaf_pairs + 1} leaf position boundaries, "
            f"got {boundaries.size}."
        )
    if not np.all(np.isfinite(boundaries)) or np.any(np.diff(boundaries) <= 0):
        raise ValueError("Leaf position boundaries must be finite and strictly ascending.")
    # The beam axis sits on the middle row, so the image spans the larger of the two
    # distances from the axis on both sides (an off-centre bank stays where it is).
    half_height = int(np.ceil(max(abs(boundaries[0]), abs(boundaries[-1]))))
    edges = np.rint(half_height + boundaries).astype(int)
    return np.append(edges, 2 * half_height)


def _warn_once_about_equal_leaf_rows() -> None:
    """Log, once per process, that an image is built without the leaf position boundaries."""
    global _equal_rows_warning_logged
    if not _equal_rows_warning_logged:
        _equal_rows_warning_logged = True
        logger.warning(
            "ControlPoint image built without leaf position boundaries: every leaf gets %s "
            "rows, which assumes equally wide leaves of %s mm. Pass leaf_boundaries (the "
            "beam's LeafPositionBoundaries) for the real leaf geometry. Logged once.",
            IMG_RES[0],
            IMG_RES[0],
        )


# Beam-limiting devices that are a single jaw pair. Their two positions are stored flat,
# ``[a, b]``; multi-leaf devices keep one ``[left, right]`` row per leaf pair.
_JAW_TYPES = frozenset({JAW_ASYMX, JAW_ASYMY, JAW_X, JAW_Y})


class ControlPoint:
    """
    Represents a single DICOM RT Plan control point and extracts device positions.

    The ControlPoint class handles the extraction and organization of device positions (MLC, jaws)
    from a DICOM RT Plan control point. It provides methods to access position data for specific
    devices, generate binary images of MLC and jaw openings, and manage missing device information.

    Attributes:
        gantry_angle (float): Gantry angle of the control point.
        cumulative_meterset_weight (float): Cumulative meterset weight for the control point.
        source_to_surface_distance (float | None): Source-to-surface distance for the control
            point; ``None`` when the plan does not state one (the DICOM tag is optional).
        beam_limiting_device_position_sequence: DICOM sequence of device positions.
        position_data (dict): Dictionary of device positions (MLC, jaws, etc.).
        is_active (bool): Whether this control point is active (from DICOM) or inactive
            (interpolated/padding).
    """

    def __init__(self):
        self.gantry_angle = None
        self.cumulative_meterset_weight = None
        self.source_to_surface_distance = None
        self.rotation_direction = None
        self.position_data: dict = {}
        self.is_active = False
        # DICOM mode only: the raw device-position sequence (set by from_dicom).
        self.beam_limiting_device_position_sequence: Any = None

    @classmethod
    def from_dicom(cls, CPInstance: FileDataset, PrevCPInstance: ControlPoint | None = None):
        """
        Initializes the ControlPoint instance with the given DICOM control point data.

        The first control point in a DICOM RT Plan beam sequence contains all necessary tags for
        device positions, while subsequent control points may only specify changes. This handles
        both cases by using the previous control point's data when necessary.

        Args:
            CPInstance (FileDataset): The DICOM control point instance extracted from the DICOM
                file.
            PrevCPInstance (ControlPoint): The previous control point instance in the sequence.
        """
        # IMRT Plans might not specify angle for all CPs
        instance = cls()
        # from_dicom is always called with a previous CP (a ControlPoint for
        # subsequent CPs, the raw first dataset for the first); the tag-missing
        # fallbacks below dereference it.
        assert PrevCPInstance is not None
        instance.gantry_angle = (
            float(CPInstance.GantryAngle)
            if hasattr(CPInstance, "GantryAngle")
            else PrevCPInstance.gantry_angle
        )

        instance.cumulative_meterset_weight = float(CPInstance.CumulativeMetersetWeight)
        if hasattr(CPInstance, "SourceToSurfaceDistance"):
            instance.source_to_surface_distance = float(CPInstance.SourceToSurfaceDistance)
        else:
            # SourceToSurfaceDistance (300A,0130) is optional. A control point without it
            # inherits the previous control point's value; for the first control point the
            # "previous" object is the raw DICOM dataset, so the distance is None.
            instance.source_to_surface_distance = getattr(
                PrevCPInstance, "source_to_surface_distance", None
            )

        # DICOM lets a control point omit BeamLimitingDevicePositionSequence when no position
        # changed since the previous control point (step-and-shoot plans do so on every second
        # one). A missing sequence is an empty one here; add_missing_device_positions below
        # then fills every device from the previous control point.
        position_sequence = getattr(CPInstance, "BeamLimitingDevicePositionSequence", None)
        instance.beam_limiting_device_position_sequence = (
            position_sequence if position_sequence is not None else []
        )
        instance.position_data = {}
        instance.is_active = True  # Regular control points from DICOM are active by default

        # Create Position Data dictionary to simplify structure
        # For the first CP, all positions are given in DICOM
        for item in instance.beam_limiting_device_position_sequence:
            pos = np.array(item.LeafJawPositions)
            left, right = np.split(pos, 2)
            pos_flipped = np.transpose([left, right])
            # Remove extra dimension, there is only one pair of each jaw (X/Y as well as
            # ASYMX/ASYMY).
            if item.RTBeamLimitingDeviceType in _JAW_TYPES:
                pos_flipped = pos_flipped.reshape(-1)
            instance.position_data[item.RTBeamLimitingDeviceType] = pos_flipped

        # Add missing device positions if not present in the position_data
        instance.add_missing_device_positions(PrevCPInstance)

        return instance

    def add_missing_device_positions(self, PrevCPInstance: ControlPoint | None = None):
        """
        Add missing device positions if not present in the position_data.
        PrevCPInstance may be either a ControlPoint (snake_case attrs) or a raw DICOM Dataset
        (PascalCase attrs) when processing the very first control point in a beam sequence.
        """
        prev_seq = getattr(
            PrevCPInstance,
            "beam_limiting_device_position_sequence",
            getattr(PrevCPInstance, "BeamLimitingDevicePositionSequence", []),
        )
        for pos in prev_seq:
            if pos.RTBeamLimitingDeviceType not in self.position_data:
                self.beam_limiting_device_position_sequence.append(pos)
                # get_pos_data is only available on ControlPoint instances
                if hasattr(PrevCPInstance, "get_pos_data"):
                    assert PrevCPInstance is not None  # a ControlPoint, per the hasattr guard
                    self.position_data[pos.RTBeamLimitingDeviceType] = PrevCPInstance.get_pos_data(
                        pos.RTBeamLimitingDeviceType
                    )
                else:
                    self.position_data[pos.RTBeamLimitingDeviceType] = self.position_data.get(
                        pos.RTBeamLimitingDeviceType
                    )

    def get_pos_data(self, key: str) -> np.ndarray | None:
        """
        Get the position data for a specific device type.

        Args:
            key (str): The key for the position data (e.g., 'ASYMX', 'ASYMY', 'MLCX').

        Returns: Union[np.ndarray, None]: The position data for the specified key, or None if the
        key does not exist.
        """
        try:
            return self.position_data[key]
        except KeyError:
            return None

    def get_asym_x(self) -> np.ndarray | None:
        """
        Get the position data for the ASYMX device.

        Returns: Union[np.ndarray, None]: The position data for the ASYMX device, or None if it does
        not exist.
        """
        return self.get_pos_data("ASYMX")

    def get_asym_y(self) -> np.ndarray | None:
        """
        Get the position data for the ASYMY device.

        Returns: Union[np.ndarray, None]: The position data for the ASYMY device, or None if it does
        not exist.
        """
        return self.get_pos_data("ASYMY")

    def get_mlc_x(self) -> np.ndarray | None:
        """
        Get the position data for the MLCX device.

        Returns: Union[np.ndarray, None]: The position data for the MLCX device, or None if it does
        not exist.
        """
        return self.get_pos_data("MLCX")

    def get_image(self, leaf_boundaries: Any | None = None):
        """
        Create a binary image representation of the MLC positions from the beams-eye-view. The
        opening between leaf pairs is represented by white pixels (1s), while the rest of the
        image is black (0s). The width is IMG_RES[1] pixels, one pixel per mm.

        With ``leaf_boundaries`` each leaf pair occupies the rows between its two boundaries
        (one row per mm, beam axis on the middle row), so leaves of unequal width are drawn with
        their real height. Without, each leaf pair occupies IMG_RES[0] rows, which is only a
        geometric image for equally wide leaves of IMG_RES[0] mm; a warning says so once.

        Args:
            leaf_boundaries (Any | None): The beam's leaf position boundaries in mm (one more
                than the number of leaf pairs), e.g. ``beam_info["LeafPositionBoundaries"]
                ["MLCX"]``. None for the equal-row image.

        Returns:
            np.ndarray: The binary image representation of the MLC positions.

        Raises:
            ValueError: If the control point holds no MLCX positions, or ``leaf_boundaries``
                does not fit the number of leaf pairs.
        """

        leafs = self.get_mlc_x()
        if leafs is None:
            raise ValueError("The control point holds no MLCX positions to draw.")
        num_leafs = leafs.shape[0]

        if leaf_boundaries is None:
            _warn_once_about_equal_leaf_rows()
        row_edges = leaf_row_edges(num_leafs, IMG_RES[0], leaf_boundaries)
        img_size = (int(row_edges[-1]), IMG_RES[1])
        img = np.zeros(img_size)

        isocenter = 0.5 * np.array(img_size)

        for leaf_index in range(num_leafs):
            leaf_pair = np.round(leafs[leaf_index, :]).astype(
                int
            )  # leaf coordinate relative to isocenter

            x1 = int(isocenter[1] + leaf_pair[0])  # left boundary of opening between leaf pairs
            x2 = int(isocenter[1] + leaf_pair[1])  # right boundary of opening between leaf pairs
            y1 = int(row_edges[leaf_index])  # lower extent of specific leaf pair
            y2 = int(row_edges[leaf_index + 1])  # upper extent of specific leaf pair

            img[y1:y2, x1:x2] = np.ones(img[y1:y2, x1:x2].shape)

        return img

    def get_jaw_image(self, leaf_boundaries: Any | None = None):
        """
        Create a binary image representation of the jaw positions from the beams-eye-view. The
        opening between jaws is represented by white pixels (1s), while the rest of the image is
        black (0s). The image has the size of the image ``get_image`` returns for the same
        ``leaf_boundaries``, so the two can be overlaid.

        Args:
            leaf_boundaries (Any | None): The beam's leaf position boundaries in mm, as for
                ``get_image``. None for the equal-row image size.

        Returns:
            np.ndarray: The binary image representation of the jaw positions.

        Raises:
            ValueError: If the control point holds no MLCX positions, or ``leaf_boundaries``
                does not fit the number of leaf pairs.
        """

        leafs = self.get_mlc_x()
        if leafs is None:
            raise ValueError("The control point holds no MLCX positions to size the image by.")
        num_leafs = leafs.shape[0]

        if leaf_boundaries is None:
            _warn_once_about_equal_leaf_rows()
        img_size = (int(leaf_row_edges(num_leafs, IMG_RES[0], leaf_boundaries)[-1]), IMG_RES[1])
        img = np.zeros(img_size)

        isocenter = 0.5 * np.array(img_size)

        # The Y jaw pair is stored flat, [y1, y2] (see _JAW_TYPES); reshape so the two
        # positions unpack whatever the nesting of the stored array.
        y1, y2 = np.asarray(self.get_asym_y(), dtype=float).reshape(-1)
        y1 = isocenter[0] + y1
        y2 = isocenter[0] + y2

        # Clamp the jaw edges to the image. Both may reach the image edge (0 or the height):
        # a jaw open to or beyond the edge hides no row.
        y1 = int(min(max(y1, 0), img_size[0]))
        y2 = int(min(max(y2, 0), img_size[0]))

        img[y1:y2, :] = np.ones(img[y1:y2, :].shape)

        return img


def interpolate_control_point(
    angle_out: float,
    cp1: ControlPoint,
    cp2: ControlPoint,
    angle_before: float,
    angle_after: float,
) -> ControlPoint:
    """
    Interpolates between two control points to create a new one at a specified angle.

    Linearly interpolates device positions and meterset weights between two control points to
    generate a new control point at a desired gantry angle. Used for uniform angular sampling.

    The three angles (``angle_out``, ``angle_before``, ``angle_after``) share one monotonic
    (unwrapped) native frame supplied by the caller
    (:meth:`pyconvert.handlers.plan.beam.Beam.interpolate`), so no gantry-angle shift is applied
    here. The interpolation weight is a ratio of angle differences, so it is correct for both
    rotation directions. The interpolated ``gantry_angle`` is stored native, mapped back to
    ``[0, 360)``.

    Args:
        angle_out (float): Target angle of the interpolated control point, in the unwrapped native
            frame.
        cp1 (ControlPoint): Control point at ``angle_before``.
        cp2 (ControlPoint): Control point at ``angle_after``.
        angle_before (float): Unwrapped native angle of ``cp1``.
        angle_after (float): Unwrapped native angle of ``cp2``.

    Returns:
        ControlPoint: Interpolated (active) control point with a native ``gantry_angle``.
    """
    cp = ControlPoint()
    cp.gantry_angle = float(angle_out) % 360.0
    cp.is_active = True  # Interpolated control points are active
    cw1, cw2 = cp1.cumulative_meterset_weight, cp2.cumulative_meterset_weight
    ssd1, ssd2 = cp1.source_to_surface_distance, cp2.source_to_surface_distance

    # Linearly interpolate all parameters between the two control points. ``length`` is the signed
    # span of the segment in the unwrapped frame (negative for a counter-clockwise arc); ``frac`` is
    # the interpolation weight in [0, 1].
    diff1 = angle_out - angle_before
    length = angle_after - angle_before

    cp.position_data = {}
    positions = (
        cp1.position_data.keys()
    )  # Assuming all CPs have the same keys after add_missing_device_positions

    if length == 0:  # i.e. border CP (beginning or end) / zero-length segment
        cp.cumulative_meterset_weight = cw1
        cp.source_to_surface_distance = ssd1
        for pos in positions:
            cp.position_data[pos] = cp1.get_pos_data(pos)
    else:
        frac = diff1 / length
        cp.cumulative_meterset_weight = cw1 + (cw2 - cw1) * frac
        # A distance the plan does not state (None) on either side stays not given.
        cp.source_to_surface_distance = (
            None if ssd1 is None or ssd2 is None else ssd1 + (ssd2 - ssd1) * frac
        )
        for pos in positions:
            # positions is the set of device keys common to both control points, so
            # both lookups are populated (interpolating between two active CPs).
            p1 = cp1.get_pos_data(pos)
            p2 = cp2.get_pos_data(pos)
            assert p1 is not None and p2 is not None
            cp.position_data[pos] = p1 + (p2 - p1) * frac

    return cp
