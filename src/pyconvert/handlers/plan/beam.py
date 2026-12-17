"""
Beam module for extracting and interpolating control points from DICOM RT Plan beams.

This module defines the Beam class, which is responsible for extracting relevant information from a
DICOM RT Plan beam object, including device boundaries, isocenter, and control points. The Beam
class provides methods for initializing meterset weights, interpolating control points to achieve a
uniform angular distribution, and handling device-specific machine parameters such as jaw and MLC
positions and monitor units.

Classes:
  - Beam: Extracts information from a DICOM RT Plan beam and interpolates its control points.

Typical usage example::

    beam = Beam(BeamDataset, meterset, plan_name)
    interpolated_cps = beam.Interpolated_CP
"""

import logging
from copy import deepcopy

import numpy as np
from pydicom.dataset import FileDataset

from pyconvert.constants import BEAM_ACCESSORIES, CANONICAL_BLD_TYPES, LEAF_MLCX, LEAF_MLCY
from pyconvert.handlers.plan.control_point import (
    ControlPoint,
    interpolate_control_point,
)
from pyconvert.handlers.plan.interpolation import InterpolationSpec

__all__ = ["Beam"]

#: ``FluenceMode`` of a beam without standard fluence shaping; it must be named by an ID.
_NON_STANDARD_FLUENCE = "NON_STANDARD"

# Floating-point tolerance (degrees) for classifying a target angle as on-arc.
_ON_ARC_TOL = 1e-9

# Largest accepted disagreement between FinalCumulativeMetersetWeight and the last control
# point's CumulativeMetersetWeight, as a fraction of the final weight. DICOM requires the
# two to be equal; this only absorbs the decimal rounding of the stored strings.
_FINAL_WEIGHT_RTOL = 1e-3

# Angles the plan model does not store. A plan must state them as 0 (or not at all): each
# of them changes the beam direction relative to the patient, and none is written back.
_UNSUPPORTED_ANGLES = (
    "TableTopEccentricAngle",
    "TableTopPitchAngle",
    "TableTopRollAngle",
    "GantryPitchAngle",
)
# Two angles closer than this (degrees, compared on the circle) are the same angle.
_TABLE_ANGLE_ATOL_DEG = 1e-6


def _angle_distance_deg(a: float, b: float) -> float:
    """Smallest absolute difference between two angles in degrees (359.9 and 0.1 are 0.2 apart)."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _sweep_pos(angle: float, native_start: float, increasing: bool) -> float:
    """Angular distance from the arc start to ``angle`` in the rotation direction.

    Args:
        angle (float): A native gantry angle in ``[0, 360)``.
        native_start (float): The arc's first (native) gantry angle.
        increasing (bool): Whether the arc sweeps in the increasing-angle direction.

    Returns:
        float: The sweep distance in ``[0, 360)`` from ``native_start`` to ``angle``
        along the rotation direction.
    """
    return (angle - native_start) % 360.0 if increasing else (native_start - angle) % 360.0


def _sweep_span(start_angle: float, stop_angle: float, increasing: bool) -> float:
    """Angular span of a pinned window in the rotation direction.

    Args:
        start_angle (float): Window start (native).
        stop_angle (float): Window stop (native).
        increasing (bool): Whether the arc sweeps in the increasing-angle direction.

    Returns:
        float: The window span in ``(0, 360]``. A zero raw span (``start == stop``)
        is treated as a full 360-degree arc.
    """
    span = (stop_angle - start_angle) % 360.0 if increasing else (start_angle - stop_angle) % 360.0
    return 360.0 if span == 0.0 else span


def _neutralize_inactive_aperture(cp: ControlPoint) -> None:
    """Blank an inactive control point's aperture to a closed-leaf sentinel.

    Sets every present beam-limiting device in ``position_data`` (MLCX/MLCY/ASYMX/
    ASYMY/X/Y - whatever the beam carries) to a zero (closed) aperture in place, so an
    inactive padding control point cannot be misread as a delivered aperture. The
    cumulative meterset weight and the ``is_active`` flag are left unchanged.

    Args:
        cp (ControlPoint): The inactive padding control point to neutralize.
    """
    for key, pos in cp.position_data.items():
        if pos is not None:
            cp.position_data[key] = np.zeros_like(pos)


class Beam:
    """
    Extracts and interpolates control points from a DICOM RT Plan beam.

    The Beam class is responsible for extracting relevant information from a DICOM RT Plan beam
    object, including device boundaries, isocenter, and control points. It provides methods for
    initializing meterset weights, interpolating control points to achieve a uniform angular
    distribution, and handling device-specific parameters such as jaw and MLC positions.

    Attributes:
        beam_number (int): The beam number from the DICOM dataset.
        beam_meterset (float): The total meterset weight for the beam.
        isocenter (np.ndarray or None): Isocenter position in mm extracted from the control points.
        gantry_rotation_direction (str): Direction of gantry rotation ("CW" or "CC").
        control_points (list): List of ControlPoint objects from the DICOM sequence.
    """

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.beam_number: int | None = None
        self.beam_meterset: float | None = None
        self.plan_type: str | None = None
        self.isocenter: np.ndarray | None = None
        self.gantry_rotation_direction: str | None = None
        self.control_points: list[ControlPoint] = []
        # DICOM mode only: set by from_dicom.
        self.beam_file: FileDataset | None = None

    @classmethod
    def from_dicom(cls, BeamFile: FileDataset, Meterset: float):
        """Create a Beam from a DICOM RT Plan beam dataset.

        Args:
            BeamFile (FileDataset): One element of the BeamSequence in an RT Plan DICOM dataset.
            Meterset (float): Total meterset for the beam.

        Returns:
            Beam: Initialized Beam instance with control points extracted from DICOM.
        """
        instance = cls()
        instance.beam_file = BeamFile  # Beam is one element of BeamSequence DICOM dataset
        instance.beam_number = instance.beam_file.BeamNumber
        instance.beam_meterset = Meterset

        # Isocenter and GantryRotationDirection are required only for the first CP
        # If there is more than one Isocenter (might be the case), we cannot handle this and raise an error  # noqa: E501
        # If there are different GantryRotationDirections (should never be the case), we assume the first one is correct  # noqa: E501
        instance.isocenter = instance._getIsocenter()
        instance.gantry_rotation_direction = instance.beam_file.ControlPointSequence[
            0
        ].GantryRotationDirection

        # TODO: Is there a better way to get the PlanType?
        # There is no required tag for the PlanType,
        # Infer it from the GantryRotationDirection and the fact that
        # VMAT plans have a rotation direction while IMRT plans do not
        instance.plan_type = (
            "VMAT" if instance.gantry_rotation_direction in ["CW", "CC"] else "IMRT"
        )

        # Initialize control points from control point sequence
        instance.control_points = []
        # Only first CP is required to have all tags in DICOM
        cp_prev = instance.beam_file.ControlPointSequence[0]
        for i in range(len(instance.beam_file.ControlPointSequence)):
            cp = instance.beam_file.ControlPointSequence[i]
            instance.control_points.append(ControlPoint.from_dicom(cp, cp_prev))
            cp_prev = instance.control_points[-1]

        # Later control points may omit unchanged positions, but the first one must define
        # every beam-limiting device: there is nothing earlier to inherit from.
        if instance.control_points and not instance.control_points[0].position_data:
            raise ValueError(
                f"Beam {instance.beam_number}: the first control point defines no "
                "beam-limiting-device positions (BeamLimitingDevicePositionSequence is "
                "missing or empty); the beam cannot be loaded."
            )

        instance._normalize_meterset_weights()

        # Set gantry_angle for IMRT plans (only first might have it)
        if instance.plan_type == "IMRT":
            angle = instance.control_points[0].gantry_angle
            for cp in instance.control_points:
                cp.gantry_angle = angle

        instance._save_info()
        instance._warn_about_dropped_accessories()

        return instance

    @classmethod
    def from_json(cls, beam_data: dict, beam_index: int):
        """Create a Beam from a previously serialized JSON dictionary.

        Args:
            beam_data (dict): Dictionary containing beam fields as produced by serialization.
            beam_index (int): Index used as the beam number.

        Returns:
            Beam: Initialized Beam instance with control points reconstructed from dict data.
        """
        instance = cls()
        # A serialized beam carries its DICOM BeamNumber; older files without it fall back
        # to the list index.
        stored_number = beam_data.get("BeamNumber")
        instance.beam_number = int(stored_number) if stored_number is not None else beam_index
        instance.beam_meterset = beam_data.get("BeamMeterset")
        instance.plan_type = beam_data.get("PlanType")
        instance.isocenter = beam_data.get("Isocenter")
        instance.gantry_rotation_direction = beam_data.get("GantryRotationDirection")

        instance.beam_info = {
            "BeamNumber": int(stored_number) if stored_number is not None else None,
            # Absent in a plan.json written before the beam name was stored.
            "BeamName": beam_data.get("BeamName"),
            "NumberOfControlPoints": beam_data.get("NumberOfControlPoints"),
            "LeafPairs": beam_data.get("LeafPairs"),
            # Absent in a plan.json written before the leaf boundaries were stored.
            "LeafPositionBoundaries": beam_data.get("LeafPositionBoundaries"),
            "BeamType": beam_data.get("BeamType"),
            "BeamMeterset": beam_data.get("BeamMeterset"),
            # Absent in a plan.json written before the dosimeter unit was stored.
            "PrimaryDosimeterUnit": beam_data.get("PrimaryDosimeterUnit"),
            "Isocenter": beam_data.get("Isocenter"),
            "NominalBeamEnergy": beam_data.get("NominalBeamEnergy"),
            # Absent in a plan.json written before the fluence mode was stored.
            "FluenceMode": beam_data.get("FluenceMode"),
            "FluenceModeID": beam_data.get("FluenceModeID"),
            "RadiationType": beam_data.get("RadiationType"),
            "SourceAxisDistance": beam_data.get("SourceAxisDistance"),
            "GantryRotationDirection": beam_data.get("GantryRotationDirection"),
            "BeamLimitingDeviceAngle": beam_data.get("BeamLimitingDeviceAngle"),
            # Absent in a plan.json written before the couch angle was stored.
            "PatientSupportAngle": beam_data.get("PatientSupportAngle"),
            "PlanType": beam_data.get("PlanType"),
            "PatientPosition": beam_data.get("PatientPosition"),
            # None when the plan states no machine name (never a placeholder text).
            "TreatmentMachineName": beam_data.get("TreatmentMachineName"),
        }

        GantryAngles = beam_data.get("GantryAngles")
        CumulativeMetersetWeights = beam_data.get("CumulativeMetersetWeights")
        SourceToSurfaceDistances = beam_data.get("SourceToSurfaceDistances")
        IsActive = beam_data.get("IsActive")

        # The scalar per-CP fields are always present in a serialized beam; a missing
        # one is a malformed-JSON error (indexing None below would already crash).
        assert (
            GantryAngles is not None
            and CumulativeMetersetWeights is not None
            and SourceToSurfaceDistances is not None
            and IsActive is not None
        )

        # Reconstruct the beam-limiting devices. A serialized beam carries all six canonical
        # keys: a present device is a per-CP position list, an absent one is None (e.g. an
        # Elekta beam without ASYMX). MLCX is required; a beam without it is malformed.
        bld_series = {}
        for bld_type in CANONICAL_BLD_TYPES:
            series = beam_data.get(bld_type)
            if series is not None:
                bld_series[bld_type] = series
        if LEAF_MLCX not in bld_series:
            raise ValueError(
                f"Serialized beam {beam_index} has no {LEAF_MLCX} positions; "
                "an MLCX beam-limiting device is required."
            )

        instance.control_points = []
        for i in range(len(GantryAngles)):
            cp = ControlPoint()
            cp.gantry_angle = GantryAngles[i]
            cp.cumulative_meterset_weight = CumulativeMetersetWeights[i]
            cp.source_to_surface_distance = SourceToSurfaceDistances[i]
            for bld_type, series in bld_series.items():
                cp.position_data[bld_type] = np.array(series[i])
            cp.is_active = IsActive[i]
            instance.control_points.append(cp)

        return instance

    @classmethod
    def from_arrays(
        cls,
        GantryAngles: np.ndarray,
        CumulativeMetersetWeights: np.ndarray,
        BeamMeterset: float,
        SourceToSurfaceDistances: np.ndarray,
        MLCX: np.ndarray,
        ASYMY: np.ndarray,
        Isocenter: np.ndarray,
    ):
        """
        Initialize a Beam Object directly from arrays of machine parameters without any metadata.

        The number of controlpoints is inferred from the length of the gantry_angles array. The
        other arrays must have the same length and correspond to the same control points in order.
        The IsActive flag for each control point is set to True by default, as we assume all
        provided control points are active.

        Args:
            GantryAngles (np.ndarray): Array of gantry angles for each control point, in degrees.
            CumulativeMetersetWeights (np.ndarray): Array of cumulative meterset weights for each
                control point.
            BeamMeterset (float): The total meterset for the beam.
            SourceToSurfaceDistances (np.ndarray): Array of source-to-surface distances for each
                control point.
            MLCX (np.ndarray): Array of MLC X positions for each control point.
            ASYMY (np.ndarray): Array of ASYM Y positions for each control point.
            Isocenter (np.ndarray): The isocenter position as a list of three coordinates.
        """
        instance = cls()
        instance.beam_number = None
        instance.beam_meterset = BeamMeterset
        instance.plan_type = None
        instance.isocenter = Isocenter
        instance.gantry_rotation_direction = None

        instance.beam_info = {
            "TreatmentMachineName": None,
        }

        instance.control_points = []
        for i in range(len(GantryAngles)):
            cp = ControlPoint()
            cp.gantry_angle = GantryAngles[i]
            cp.cumulative_meterset_weight = CumulativeMetersetWeights[i]
            cp.source_to_surface_distance = SourceToSurfaceDistances[i]
            cp.position_data["MLCX"] = np.array(MLCX[i])
            cp.position_data["ASYMY"] = np.array(ASYMY[i])
            cp.is_active = True
            instance.control_points.append(cp)

        return instance

    def interpolate(self, spec: InterpolationSpec) -> list[ControlPoint]:
        """
        Interpolate the beam's control points onto the spec's sample grid, in native angles.

        Works in the native (RayStation / IEC / DICOM) gantry-angle convention, the same as the
        non-interpolated path and the source DICOM, so interpolated angles carry no offset:

        1. The stored gantry angles are unwrapped with :func:`numpy.unwrap` (period 360) into a
           monotonic sequence that follows the rotation direction. VMAT control points are only a
           few degrees apart, so the per-step direction is unambiguous and an arc that crosses
           gantry 0/360 becomes a contiguous, non-wrapping range that ``searchsorted`` can bracket.
        2. The target angles come from the spec: an explicit ``angles`` list, or a ``num_points`` /
           ``spacing_deg`` grid over either the beam's true arc extent (default) or a pinned
           absolute ``start_angle`` / ``stop_angle`` window.
        3. Each target on the real arc is linearly interpolated between its bracketing control
           points (active), with the stored ``gantry_angle`` mapped back to ``[0, 360)``. A target
           outside the real arc (only possible under a pinned window or an explicit off-arc
           ``angles`` value) becomes inactive padding: a deep copy of a boundary control point
           with ``is_active = False`` (boundary-flat meterset weight, boundary aperture). In a
           pinned window the padding follows the window's order: positions before the arc copy
           its first control point, positions after it copy its last, so the cumulative meterset
           weight never decreases along the frame. Where the window has no such order (an
           explicit ``angles`` list, or a full-circle window that starts inside the arc) the
           boundary nearer in angle is copied. When
           ``spec.neutralize_inactive_cps`` is set, those inactive padding CPs additionally have
           their ``MLCX`` / ``ASYMY`` blanked to a closed-leaf sentinel (meterset/``is_active``
           unchanged).

        The per-arc default (``num_points`` / ``spacing_deg``, no pinned window) samples exactly the
        arc extent, so every control point is active and no padding is produced.

        Args:
            spec (InterpolationSpec): Validated sampling specification.

        Returns:
            List[ControlPoint]: List of interpolated control points on the requested grid, with
            native gantry angles.

        Raises:
            ValueError: If a pinned window leaves part of the beam's arc outside it. (An
                explicit ``angles`` list may sample any part of the arc; a plan sampled that
                way is not a complete delivery, which the RTPLAN writer checks.)
        """
        if not self.control_points:
            return []

        angles = np.array([cp.gantry_angle for cp in self.control_points], dtype=float)
        # Unwrap into a monotonic sequence following the rotation direction; this makes a
        # 0/360-crossing arc contiguous and is direction-safe for small per-CP steps.
        unwrapped = np.unwrap(angles, period=360.0)

        n_angles = len(unwrapped)
        arc_start = float(unwrapped[0])
        arc_stop = float(unwrapped[-1])
        increasing = arc_stop >= arc_start
        sign = 1.0 if increasing else -1.0
        arc_span = abs(arc_stop - arc_start)
        native_start = float(angles[0])
        # searchsorted needs an ascending array; negate a descending (CC) sequence and the query.
        search_arr = unwrapped if increasing else -unwrapped

        def _interp_on_arc(target_unwrapped: float) -> ControlPoint:
            query = target_unwrapped if increasing else -target_unwrapped
            pos = int(np.searchsorted(search_arr, query, side="left"))
            idx_after = min(pos, n_angles - 1)
            idx_before = max(idx_after - 1, 0)
            return interpolate_control_point(
                target_unwrapped,
                self.control_points[idx_before],
                self.control_points[idx_after],
                float(unwrapped[idx_before]),
                float(unwrapped[idx_after]),
            )

        # Per-arc default (count/spacing over the true extent, no pinned window): every grid point
        # lies on the arc, so all control points are active.
        if spec.angles is None and not spec.has_pinned_window:
            grid = spec.build_grid(arc_start, arc_stop)
            return [_interp_on_arc(float(target)) for target in grid]

        # Otherwise resolve native target angles (explicit list, or count/spacing over a pinned
        # absolute window) and classify each against the real arc extent.
        # Position of each target in the window (degrees from the window start, in rotation
        # order), set only when the arc lies in the window in one piece.
        window_positions: list[float] | None = None
        lead = 0.0
        if spec.angles is not None:
            targets_native = [float(a) for a in spec.angles]
        else:
            assert spec.start_angle is not None and spec.stop_angle is not None  # pinned window
            window_span = _sweep_span(float(spec.start_angle), float(spec.stop_angle), increasing)
            # A pinned window must contain the arc: positions beyond it become inactive
            # padding. A window that cuts off part of the arc would drop part of the delivery
            # while the beam meterset still claims the full dose, so it is rejected. A
            # full-circle window contains every arc.
            lead = _sweep_pos(native_start, float(spec.start_angle), increasing)
            if lead > 360.0 - _ON_ARC_TOL:
                lead -= 360.0
            is_full_circle = window_span >= 360.0 - _ON_ARC_TOL
            if not is_full_circle and lead + arc_span > window_span + _ON_ARC_TOL:
                raise ValueError(
                    f"Beam {self.beam_number}: the interpolation window "
                    f"{float(spec.start_angle):g} -> {float(spec.stop_angle):g} deg does not "
                    f"contain the arc {native_start:g} -> {float(angles[-1]):g} deg "
                    f"({arc_span:g} deg, {'increasing' if increasing else 'decreasing'} gantry "
                    "angle). Sampling it would cut off part of the delivery; use a window that "
                    "contains the whole arc."
                )
            grid = spec.build_grid(
                float(spec.start_angle), float(spec.start_angle) + sign * window_span
            )
            targets_native = [float(g % 360.0) for g in grid]
            # Always true for a partial window (checked above); false only for a full-circle
            # window that starts inside the arc, where the arc wraps around the frame.
            if lead + arc_span <= window_span + _ON_ARC_TOL:
                window_positions = [abs(float(g) - float(spec.start_angle)) for g in grid]

        out: list[ControlPoint] = []
        for target_index, target_native in enumerate(targets_native):
            pos = _sweep_pos(target_native, native_start, increasing)
            # Normalise a near-start floating-point wrap (~360) back to ~0 (on-arc at the start).
            if pos > 360.0 - _ON_ARC_TOL:
                pos -= 360.0
            if pos <= arc_span + _ON_ARC_TOL:
                out.append(_interp_on_arc(arc_start + sign * pos))
            else:
                # Off-arc: inactive boundary-copied padding.
                if window_positions is not None:
                    # Window order: before the arc -> its first CP, after it -> its last CP.
                    boundary = (
                        self.control_points[0]
                        if window_positions[target_index] < lead
                        else self.control_points[-1]
                    )
                else:
                    # No window order: copy the arc end nearer in angle.
                    gap_to_stop = pos - arc_span
                    gap_to_start = 360.0 - pos
                    boundary = (
                        self.control_points[-1]
                        if gap_to_stop <= gap_to_start
                        else self.control_points[0]
                    )
                cp = deepcopy(boundary)
                cp.is_active = False
                cp.gantry_angle = target_native % 360.0
                if spec.neutralize_inactive_cps:
                    _neutralize_inactive_aperture(cp)
                out.append(cp)

        return out

    def _normalize_meterset_weights(self) -> None:
        """Rescale the control points' cumulative meterset weights to run from 0 to 1.

        DICOM fixes no scale for CumulativeMetersetWeight: the meterset at a control point is
        ``BeamMeterset * CumulativeMetersetWeight / FinalCumulativeMetersetWeight`` (PS3.3
        C.8.8.14.1), and the final weight may be 1, 100, the beam meterset, or anything else.
        Dividing by the final weight gives the delivered fraction, which is comparable across
        planning systems. The division is linear, so it commutes with control-point
        interpolation.

        A beam with final weight 1 is left untouched, and a final weight of 0 (a beam that
        delivers nothing) is left as stated.

        Raises:
            ValueError: If FinalCumulativeMetersetWeight disagrees with the last control
                point's weight by more than ``_FINAL_WEIGHT_RTOL`` of itself (DICOM requires
                them to be equal).
        """
        if not self.control_points:
            return
        assert self.beam_file is not None  # DICOM mode only
        last_weight = float(self.control_points[-1].cumulative_meterset_weight)
        stated = getattr(self.beam_file, "FinalCumulativeMetersetWeight", None)
        final_weight = last_weight if stated is None else float(stated)
        if abs(final_weight - last_weight) > _FINAL_WEIGHT_RTOL * abs(final_weight):
            raise ValueError(
                f"Beam {self.beam_number}: FinalCumulativeMetersetWeight is {final_weight} but "
                f"the last control point's CumulativeMetersetWeight is {last_weight}; DICOM "
                "requires them to be equal."
            )
        if final_weight in (0.0, 1.0):
            return
        for cp in self.control_points:
            cp.cumulative_meterset_weight = float(cp.cumulative_meterset_weight) / final_weight

    def _save_info(self):
        """Populate beam_info dict with metadata extracted from the DICOM beam dataset."""
        self.beam_info = {}

        # The fraction group and per-beam RTDOSE reference a beam by its BeamNumber, so it
        # is stored and written back unchanged.
        self.beam_info["BeamNumber"] = int(self.beam_number)
        # Optional in DICOM (Type 3): the name as stated, or None.
        self.beam_info["BeamName"] = self._stated_text("BeamName")

        num_leaf_pairs = None
        for device in self.beam_file.BeamLimitingDeviceSequence:
            if device.RTBeamLimitingDeviceType == "MLCX":
                num_leaf_pairs = device.NumberOfLeafJawPairs
        if num_leaf_pairs is None:
            # MLCX is required throughout the plan model (Beam.from_json rejects a beam
            # without it too); say so here instead of failing on an unbound variable.
            raise ValueError(
                f"Beam {self.beam_number} has no MLCX beam-limiting device; beams without "
                "an MLCX are not supported."
            )

        # Information that is not relevant for preprocessing is only stored in
        # the BeamInfo dictionary but not class attributes
        self.beam_info["NumberOfControlPoints"] = int(self.beam_file.NumberOfControlPoints)
        self.beam_info["LeafPairs"] = int(num_leaf_pairs)
        self.beam_info["LeafPositionBoundaries"] = self._leaf_position_boundaries()
        self.beam_info["BeamType"] = self.beam_file.BeamType
        self.beam_info["BeamMeterset"] = float(self.beam_meterset)
        # The unit BeamMeterset is given in (MU or MINUTE). Optional in DICOM (Type 3): as
        # stated, or None (not assumed to be MU).
        self.beam_info["PrimaryDosimeterUnit"] = self._stated_text("PrimaryDosimeterUnit")
        self.beam_info["Isocenter"] = [float(p) for p in self.isocenter]
        stated_energy = getattr(self.beam_file.ControlPointSequence[0], "NominalBeamEnergy", None)
        if stated_energy is None or stated_energy == "":
            # Not stated by the plan.
            self.beam_info["NominalBeamEnergy"] = None
        else:
            # ``:g`` keeps the value as stated (6 -> "6MV", 2.5 -> "2.5MV"). The unit follows
            # the radiation type: megavolt for photon beams, megaelectronvolt for particles.
            unit = "MV" if str(self.beam_file.RadiationType).upper() == "PHOTON" else "MeV"
            self.beam_info["NominalBeamEnergy"] = f"{float(stated_energy):g}{unit}"
        fluence_mode, fluence_mode_id = self._stated_fluence_mode()
        self.beam_info["FluenceMode"] = fluence_mode
        self.beam_info["FluenceModeID"] = fluence_mode_id
        self.beam_info["RadiationType"] = self.beam_file.RadiationType
        self.beam_info["SourceAxisDistance"] = (
            float(self.beam_file.SourceAxisDistance)
            if hasattr(self.beam_file, "SourceAxisDistance")
            else None
        )
        self.beam_info["GantryRotationDirection"] = self.gantry_rotation_direction
        self.beam_info["BeamLimitingDeviceAngle"] = self._collimator_angle()
        self.beam_info["PatientSupportAngle"] = self._patient_support_angle()
        self.beam_info["PlanType"] = self.plan_type
        # Type 2 in DICOM: present but possibly empty. Not stated -> None.
        machine_name = str(getattr(self.beam_file, "TreatmentMachineName", "") or "").strip()
        self.beam_info["TreatmentMachineName"] = machine_name or None

    def _stated_fluence_mode(self) -> tuple[str | None, str | None]:
        """Return the beam's fluence mode and its identifier, as the plan states them.

        ``PrimaryFluenceModeSequence`` (optional, one item) tells a beam with standard fluence
        shaping (``STANDARD``, e.g. flattened) from one without (``NON_STANDARD``, named by
        ``FluenceModeID``, e.g. flattening-filter-free). ``NominalBeamEnergy`` is the same for
        both, so without this a "6MV" beam does not say which of the two it is.

        Returns:
            tuple[str | None, str | None]: ``(FluenceMode, FluenceModeID)``; each None when the
            plan does not state it (not assumed to be ``STANDARD``).

        Raises:
            ValueError: If the plan lists more than one fluence mode for the beam (only a
                single item is permitted, PS3.3 C.8.8.14).
        """
        assert self.beam_file is not None
        items = getattr(self.beam_file, "PrimaryFluenceModeSequence", None) or []
        if len(items) == 0:
            return None, None
        if len(items) > 1:
            raise ValueError(
                f"Beam {self.beam_number}: PrimaryFluenceModeSequence holds {len(items)} items; "
                "only one fluence mode per beam is permitted."
            )
        mode = str(getattr(items[0], "FluenceMode", "") or "").strip() or None
        mode_id = str(getattr(items[0], "FluenceModeID", "") or "").strip() or None
        if mode == _NON_STANDARD_FLUENCE and mode_id is None:
            self.logger.warning(
                "Beam %s states a NON_STANDARD fluence mode without a FluenceModeID, so the "
                "plan does not say which mode it is. Stored as stated.",
                self.beam_number,
            )
        return mode, mode_id

    def _carried_accessories(self) -> dict[str, int]:
        """Count the accessories of the source beam that the plan model does not hold.

        Returns:
            dict[str, int]: ``{accessory name: count}`` for each wedge, compensator, bolus or
            block the beam carries (empty for a beam without any). The count is the larger of
            the stated number and the number of items actually listed, so a beam whose count
            and list disagree is still reported.
        """
        assert self.beam_file is not None
        carried: dict[str, int] = {}
        for name, count_keyword, sequence_keyword in BEAM_ACCESSORIES:
            stated = getattr(self.beam_file, count_keyword, None)
            stated_count = 0 if stated is None or stated == "" else int(stated)
            listed = getattr(self.beam_file, sequence_keyword, None)
            count = max(stated_count, len(listed or []))
            if count > 0:
                carried[name] = count
        return carried

    def _warn_about_dropped_accessories(self) -> None:
        """Warn when the source beam carries accessories that are dropped on load.

        Wedges, compensators, blocks and bolus are not part of the plan model, so the beam is
        loaded and written back without them, although the case's dose was calculated with
        them.
        """
        carried = self._carried_accessories()
        if carried:
            self.logger.warning(
                "Beam %s carries %s. The plan model does not hold these: the beam is loaded "
                "and written back WITHOUT them, while the dose of the case was calculated "
                "with them.",
                self.beam_number,
                ", ".join(f"{count} x {name}" for name, count in carried.items()),
            )

    def _stated_text(self, keyword: str) -> str | None:
        """Return a text attribute of the beam as the plan states it.

        Args:
            keyword (str): DICOM keyword of an attribute of the beam (e.g. ``"BeamName"``).

        Returns:
            str | None: The stated text, or None when the attribute is absent, empty or blank.
        """
        assert self.beam_file is not None
        text = str(getattr(self.beam_file, keyword, "") or "")
        return text if text.strip() else None

    def _leaf_position_boundaries(self) -> dict[str, list[float]]:
        """Return the leaf position boundaries the plan states, per multi-leaf device.

        The boundaries (``LeafPositionBoundaries``, mm at the isocentre plane) give the width
        and position of every leaf. Together with the leaf positions they define the aperture,
        and as a property of the collimator they cannot be derived from the rest of the plan
        model. They are stored so that a plan written back without its source DICOM carries
        the real leaf geometry.

        Returns:
            dict[str, list[float]]: ``{device type: boundaries}`` for each ``MLCX`` / ``MLCY``
            device that states its boundaries. A device that states none is left out.

        Raises:
            ValueError: If a device states a number of boundaries other than its number of
                leaf pairs plus one.
        """
        assert self.beam_file is not None
        stated: dict[str, list[float]] = {}
        for device in self.beam_file.BeamLimitingDeviceSequence:
            device_type = str(device.RTBeamLimitingDeviceType)
            if device_type not in (LEAF_MLCX, LEAF_MLCY):
                continue
            raw = getattr(device, "LeafPositionBoundaries", None)
            if raw is None or raw == "":
                continue
            boundaries = [float(v) for v in np.atleast_1d(np.asarray(raw, dtype=float))]
            if not boundaries:
                continue
            leaf_pairs = int(device.NumberOfLeafJawPairs)
            if len(boundaries) != leaf_pairs + 1:
                raise ValueError(
                    f"Beam {self.beam_number}: {device_type} states {leaf_pairs} leaf pairs but "
                    f"{len(boundaries)} leaf position boundaries; {leaf_pairs + 1} are required "
                    "(one more than the number of leaf pairs)."
                )
            stated[device_type] = boundaries
        return stated

    def _collimator_angle(self) -> float:
        """Return the beam's collimator angle and refuse a collimator that turns during the beam.

        The plan model stores one collimator angle per beam (``BeamLimitingDeviceAngle`` of
        the first control point). DICOM states the angle at the first control point and again
        wherever it changes (PS3.3 C.8.8.14), so another angle at a later control point means
        the collimator rotates during the beam, which the model cannot represent.

        Returns:
            float: The collimator angle in degrees, as stated at the first control point.

        Raises:
            ValueError: If a later control point states an angle other than the first one
                (compared on the circle, so 0 and 360 are the same angle).
        """
        assert self.beam_file is not None
        control_points = self.beam_file.ControlPointSequence
        first = float(control_points[0].BeamLimitingDeviceAngle)
        for index, cp in enumerate(control_points[1:], start=1):
            value = getattr(cp, "BeamLimitingDeviceAngle", None)
            if value is None or value == "":
                continue
            if _angle_distance_deg(float(value), first) > _TABLE_ANGLE_ATOL_DEG:
                raise ValueError(
                    f"Beam {self.beam_number}: BeamLimitingDeviceAngle changes within the beam "
                    f"({first:g} deg at control point 0, {float(value):g} deg at control point "
                    f"{index}). The plan model stores one collimator angle per beam, so "
                    "collimator rotation during a beam is not supported."
                )
        return first

    def _patient_support_angle(self) -> float | None:
        """Return the beam's couch angle and refuse table geometry the model cannot hold.

        The plan model stores one couch angle per beam (``PatientSupportAngle``, the rotation of
        the patient support about the vertical axis). Anything else would be written back as 0,
        i.e. as a different beam direction, so it is refused on load:

        * a couch angle that changes between control points (couch motion during the beam);
        * a non-zero table top eccentric, pitch or roll angle, or gantry pitch angle.

        Returns:
            float | None: The couch angle in degrees as stated by the plan, or None when no
            control point states one.

        Raises:
            ValueError: If the couch angle changes within the beam, or a table top eccentric,
                pitch or roll angle or the gantry pitch angle is not 0.
        """
        assert self.beam_file is not None
        control_points = self.beam_file.ControlPointSequence
        for tag in _UNSUPPORTED_ANGLES:
            for cp in control_points:
                value = getattr(cp, tag, None)
                if value is not None and _angle_distance_deg(float(value), 0.0) > (
                    _TABLE_ANGLE_ATOL_DEG
                ):
                    raise ValueError(
                        f"Beam {self.beam_number}: {tag} is {float(value):g} deg. The plan model "
                        "does not store this angle; the beam would be written back without it, "
                        "i.e. with another direction, so this plan is not supported."
                    )
        stated = [
            float(cp.PatientSupportAngle)
            for cp in control_points
            if getattr(cp, "PatientSupportAngle", None) is not None
        ]
        if not stated:
            return None
        for value in stated[1:]:
            if _angle_distance_deg(value, stated[0]) > _TABLE_ANGLE_ATOL_DEG:
                raise ValueError(
                    f"Beam {self.beam_number}: PatientSupportAngle changes within the beam "
                    f"({stated[0]:g} deg, then {value:g} deg). The plan model stores one couch "
                    "angle per beam, so couch motion during a beam is not supported."
                )
        return stated[0]

    def _getIsocenter(self) -> np.ndarray | None:
        """
        Extract isocenter position from the first control point
        and check if no other control point has an isocenter position
        If other has it, then it changes during beam which we cannot handle
        """
        assert self.beam_file is not None  # _getIsocenter is only called in DICOM mode
        isocenter = self.beam_file.ControlPointSequence[0].IsocenterPosition
        for cp in self.beam_file.ControlPointSequence[1:]:
            if hasattr(cp, "IsocenterPosition"):
                if isocenter != [p.real for p in cp.IsocenterPosition]:
                    self.logger.error("INVALID BEAM")
                    raise AttributeError("Beam has multiple isocenter positions")
        return np.array(isocenter)
