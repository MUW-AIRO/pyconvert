"""Reverse-path writer: build an RTPLAN from a processed Plan handler.

Part of the DICOM reverse path (``pyconvert.writers``). ``create_dicom_plan`` writes
a preprocessed :class:`~pyconvert.handlers.plan.plan_handler.Plan` back to an RTPLAN,
deep-copying the source dataset and remapping the Frame of Reference to the
shared case anchor. Interpolated control-point gantry angles are written in the
native RayStation / IEC / DICOM convention (no offset).
"""

import logging
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
from pydicom import Dataset
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from pyconvert.constants import BEAM_ACCESSORIES, CANONICAL_BLD_TYPES, LEAF_MLCX, LEAF_MLCY
from pyconvert.handlers.plan.plan_handler import Plan

# BLD types written as multi-leaf collimators (banked LeafJawPositions via
# _format_mlc_positions); every other canonical type is a two-value jaw.
_MLC_BLD_TYPES = frozenset({LEAF_MLCX, LEAF_MLCY})


def _format_energy(value) -> float | None:
    """Convert a stored ``NominalBeamEnergy`` to the number to write, if one is stated.

    Args:
        value: The beam dict's ``NominalBeamEnergy``: a string such as ``"6MV"``,
            ``"2.5MV"`` or ``"9MeV"`` (particle beams), a bare number, ``None`` (the plan
            states no energy), or ``"Unknown"`` (what plan.json files written before the
            reader stored ``None`` carry).

    Returns:
        float | None: The energy as a number, or ``None`` when the plan states none; the
        caller then omits ``NominalBeamEnergy`` (300A,0114, optional in a control point).
    """
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text or text.upper() == "UNKNOWN":
            return None
        for unit in ("MeV", "MV"):
            if text.endswith(unit):
                text = text[: -len(unit)]
                break
        return float(text)
    return float(value)


def _format_mlc_positions(mlc_positions, leaf_pairs: int) -> list[float]:
    mlc = np.asarray(mlc_positions, dtype=float)
    if mlc.ndim == 2 and mlc.shape[1] == 2:
        left = mlc[:, 0]
        right = mlc[:, 1]
        return np.concatenate([left, right]).tolist()
    if mlc.size == 2 * leaf_pairs:
        return mlc.reshape(-1).tolist()
    raise ValueError(
        f"Unexpected MLC shape {mlc.shape}, expected ({leaf_pairs}, 2) or ({2 * leaf_pairs},)"
    )


def _resolve_beam_number(beam: dict, beam_idx: int) -> int:
    """Return the DICOM BeamNumber to write for a plan_info beam dict.

    Args:
        beam (dict): One entry of ``plan_info["BeamSequence"]``.
        beam_idx (int): Zero-based position of the beam in that list.

    Returns:
        int: The beam's stored ``BeamNumber`` (its source DICOM identity). Only a beam dict
        without one (a plan built from arrays, or a plan.json written before the key
        existed) is numbered by position, ``beam_idx + 1``.
    """
    number = beam.get("BeamNumber")
    return int(number) if number is not None else beam_idx + 1


logger = logging.getLogger(__name__)

# Tolerance for comparing a cumulative meterset weight with 0 or 1.
_WEIGHT_ATOL = 1e-6


def _require_complete_delivery(weights: list[float], beam_number: int) -> None:
    """Reject a beam whose control points do not describe the whole delivery.

    A deliverable beam starts at cumulative meterset weight 0 and ends on its final weight
    (PS3.3 C.8.8.14). Weights are stored as the delivered fraction, so a beam sampled at
    angles that do not reach both ends of its arc starts above 0 or ends below 1; written as
    it is, it would describe only part of the treatment under the full beam meterset.

    A last weight above 1 is a beam on its source scale (an older plan.json with
    unnormalised weights) and is accepted, as is a beam whose weights are all zero.

    Args:
        weights (list[float]): The cumulative meterset weights to be written, in order.
        beam_number (int): The beam number, for the error message.

    Raises:
        ValueError: If the first weight is not 0, or the last weight lies below 1 (and the
            weights are not all zero).
    """
    if not weights or not any(weights):
        return
    first, last = weights[0], weights[-1]
    if abs(first) > _WEIGHT_ATOL or last < 1.0 - _WEIGHT_ATOL:
        raise ValueError(
            f"Beam {beam_number}: the control points do not describe the whole delivery "
            f"(cumulative meterset weight runs from {first:g} to {last:g}, expected 0 to 1). "
            "This happens when a plan is sampled at angles that do not reach both ends of its "
            "arc; such a beam cannot be written as a deliverable RTPLAN."
        )


# Value written to PatientAdditionalPosition for a beam whose patient position is not known.
_UNKNOWN_PATIENT_POSITION = "UNKNOWN"


def _stated_patient_position(beam: dict) -> str | None:
    """Return the patient position a beam dict states, or None when it states none.

    Args:
        beam: One entry of ``plan_info["BeamSequence"]``.

    Returns:
        str | None: The DICOM patient position (``HFS``, ``FFP``, ...). None when the key is
        absent or empty, and for the placeholder ``"Unknown"`` that plan.json files written
        before the reader stored ``null`` carry.
    """
    value = beam.get("PatientPosition")
    if value is None or str(value).strip() == "" or str(value).strip().lower() == "unknown":
        return None
    return str(value)


def _build_patient_setups(beams: list[dict], beam_datasets: list[Dataset]) -> list[Dataset]:
    """Build the PatientSetupSequence and point every written beam at its setup.

    One setup is written per distinct patient position among the beams, numbered from 1 in
    order of first use, and each beam's ``ReferencedPatientSetupNumber`` is set to its setup:
    beams with different positions stay apart, and no beam keeps a setup number of the source
    plan that does not exist in the written one.

    A beam whose position is not known gets a setup without ``PatientPosition`` and with
    ``PatientAdditionalPosition = "UNKNOWN"``. The RT Patient Setup Module requires one of
    the two (PS3.3 C.8.8.12).

    Args:
        beams: The beam dicts, in written order.
        beam_datasets: The built beam datasets, same order (modified in place).

    Returns:
        list[Dataset]: The patient setup items.
    """
    setup_numbers: dict[str | None, int] = {}
    setups: list[Dataset] = []
    for beam, beam_ds in zip(beams, beam_datasets, strict=True):
        position = _stated_patient_position(beam)
        if position not in setup_numbers:
            setup = Dataset()
            setup.PatientSetupNumber = len(setups) + 1
            if position is None:
                setup.PatientAdditionalPosition = _UNKNOWN_PATIENT_POSITION
                logger.warning(
                    "The plan states no patient position for beam %s; its patient setup is "
                    "written with PatientAdditionalPosition = %s and no PatientPosition.",
                    int(beam_ds.BeamNumber),
                    _UNKNOWN_PATIENT_POSITION,
                )
            else:
                setup.PatientPosition = position
            setup_numbers[position] = int(setup.PatientSetupNumber)
            setups.append(setup)
        beam_ds.ReferencedPatientSetupNumber = setup_numbers[position]
    return setups


def _control_points_to_write(beam: dict, num_cps: int, beam_number: int) -> list[int]:
    """Select the control points of a beam that belong in the written RTPLAN.

    A beam interpolated in a pinned window carries inactive padding control points
    (``IsActive`` False): positions of the common angular frame that lie outside the real
    arc. They exist for the array representation, not for delivery; written as they are,
    the RTPLAN would describe an arc as wide as the window. Only the active control points
    are written.

    Exception: when an end of the arc does not lie on the frame's grid, the neighbouring
    padding control point holds the arc end's weight (0 or 1) and aperture and is kept, so
    the written arc ends less than one grid step outside the real arc with the whole
    meterset. This is logged.

    Args:
        beam (dict): One entry of ``plan_info["BeamSequence"]``.
        num_cps (int): Number of control points the beam dict describes.
        beam_number (int): The beam number, for messages.

    Returns:
        list[int]: Indices into the beam's per-control-point lists, in stored order. All
        indices when the beam carries no ``IsActive`` list or no inactive control point.

    Raises:
        ValueError: If ``IsActive`` is shorter than the control points, or no control point
            is active.
    """
    flags = beam.get("IsActive")
    if flags is None:
        return list(range(num_cps))
    if len(flags) < num_cps:
        raise ValueError(
            f"Beam {beam_number}: IsActive has {len(flags)} entries for {num_cps} control points."
        )
    active = [bool(flag) for flag in flags[:num_cps]]
    if all(active):
        return list(range(num_cps))
    if not any(active):
        raise ValueError(
            f"Beam {beam_number}: no control point is active, so there is nothing to deliver. "
            "This happens when no position of the interpolation grid lies on the beam's arc."
        )

    weights = [float(w) for w in beam.get("CumulativeMetersetWeights", [])[:num_cps]]
    tol = _WEIGHT_ATOL * max(1.0, max(abs(w) for w in weights))
    selected = {i for i in range(num_cps) if active[i]}
    kept_padding = []
    for i in sorted(selected):
        # Padding before an active run that holds a lower weight is the arc's start;
        # padding after a run that holds a higher weight is the arc's end.
        if i > 0 and not active[i - 1] and weights[i - 1] < weights[i] - tol:
            kept_padding.append(i - 1)
        if i + 1 < num_cps and not active[i + 1] and weights[i + 1] > weights[i] + tol:
            kept_padding.append(i + 1)
    if kept_padding:
        gantry_angles = beam.get("GantryAngles", [])
        logger.warning(
            "Beam %s: an end of the arc does not lie on the interpolation grid; the written "
            "arc ends on the neighbouring grid angle(s) %s to keep the whole meterset.",
            beam_number,
            [float(gantry_angles[i]) for i in kept_padding],
        )
    return sorted(selected.union(kept_padding))


def _in_delivery_order(
    cp_indices: list[int], weights: list[float], gantry_angles: list[float], beam_number: int
) -> list[int]:
    """Put the control points to write into the order in which they are delivered.

    DICOM lists control points in delivery order, so the cumulative meterset weight never
    decreases. A full-circle interpolation frame that starts inside the arc stores the arc
    in angle order instead: first the part of the arc from the frame's start angle to the
    arc's end, then the arc's start up to the frame's start angle again. The weights then
    drop exactly once, where the arc's end is followed by its start. Starting the sequence
    after that drop restores the delivery order. The frame's first and last position are
    the same gantry angle with the same weight; only one of the two is written.

    Args:
        cp_indices (list[int]): Indices of the control points to write, in stored order.
        weights (list[float]): The beam's cumulative meterset weights (all positions).
        gantry_angles (list[float]): The beam's gantry angles (all positions).
        beam_number (int): The beam number, for messages.

    Returns:
        list[int]: The same indices in delivery order (unchanged when no weight drops).

    Raises:
        ValueError: If the weights drop more than once, i.e. the control points are not one
            delivery stored from another starting point.
    """
    if len(cp_indices) < 2:
        return cp_indices
    values = [float(weights[i]) for i in cp_indices]
    tol = _WEIGHT_ATOL * max(1.0, max(abs(v) for v in values))
    drops = [k for k in range(len(values) - 1) if values[k + 1] < values[k] - tol]
    if not drops:
        return cp_indices

    stored_first, stored_last = cp_indices[0], cp_indices[-1]
    ordered = cp_indices[drops[0] + 1 :] + cp_indices[: drops[0] + 1]
    angle_gap = abs(
        (float(gantry_angles[stored_last]) - float(gantry_angles[stored_first]) + 180.0) % 360.0
        - 180.0
    )
    if angle_gap < 1e-6 and abs(values[-1] - values[0]) <= tol:
        ordered.remove(stored_first)  # the frame's closing position repeats its first

    ordered_values = [float(weights[i]) for i in ordered]
    if len(drops) > 1 or any(
        b < a - tol for a, b in zip(ordered_values, ordered_values[1:], strict=False)
    ):
        raise ValueError(
            f"Beam {beam_number}: the cumulative meterset weight decreases at more than one "
            "control point, so the control points are not in a delivery order and cannot be "
            "written as an RTPLAN beam."
        )
    logger.info(
        "Beam %s: control points were stored in angle order starting inside the arc; written "
        "in delivery order starting at gantry angle %s.",
        beam_number,
        float(gantry_angles[ordered[0]]),
    )
    return ordered


#: Placeholder text older plan.json files hold where a value was not stated.
_LEGACY_NOT_STATED = "Unknown"


#: The two values ``FluenceMode`` may take (enumerated, PS3.3 C.8.8.14).
_FLUENCE_MODES = ("STANDARD", "NON_STANDARD")


def _fluence_mode_item(beam: dict, beam_number: int) -> Dataset | None:
    """Build the ``PrimaryFluenceModeSequence`` item for the fluence mode the plan data states.

    Args:
        beam (dict): One entry of ``plan_info["BeamSequence"]``.
        beam_number (int): Beam number, for the messages.

    Returns:
        Dataset | None: The item holding ``FluenceMode`` and, when stated, ``FluenceModeID``;
        None when the plan data states no fluence mode (the caller then keeps what a copied
        source beam carries, or writes no sequence).

    Raises:
        ValueError: If the stated mode is not ``STANDARD`` or ``NON_STANDARD``, or an ID is
            stated without a mode.
    """
    stored_mode = beam.get("FluenceMode")
    stored_id = beam.get("FluenceModeID")
    mode = None if stored_mode is None or str(stored_mode).strip() == "" else str(stored_mode)
    mode_id = None if stored_id is None or str(stored_id).strip() == "" else str(stored_id)
    if mode is None:
        if mode_id is not None:
            raise ValueError(
                f"Beam {beam_number}: FluenceModeID {mode_id!r} is stated without a FluenceMode."
            )
        return None
    if mode not in _FLUENCE_MODES:
        raise ValueError(
            f"Beam {beam_number}: FluenceMode must be one of {list(_FLUENCE_MODES)}, got {mode!r}."
        )
    item = Dataset()
    item.FluenceMode = mode
    if mode_id is not None:
        item.FluenceModeID = mode_id
    elif mode == "NON_STANDARD":
        logger.warning(
            "Beam %s: the plan data states a NON_STANDARD fluence mode without a "
            "FluenceModeID; written as stated, so the plan does not say which mode it is.",
            beam_number,
        )
    return item


def _stated_or_copied(
    stored: Any, beam_ds: Dataset, keyword: str, placeholder: str | None = _LEGACY_NOT_STATED
) -> Any:
    """Return a value as stated in the plan data, else as carried by the copied source beam.

    Args:
        stored (Any): The value from the beam dict (None, an empty text or ``placeholder`` all
            mean "not stated").
        beam_ds (Dataset): The beam being built; a deep copy of the source beam when the plan
            still has its source DICOM, otherwise empty.
        keyword (str): DICOM keyword of the attribute in ``beam_ds``.
        placeholder (str | None): Text that stands for "not stated" in older plan.json files
            (``"Unknown"``). None for attributes that never held a placeholder, so that a
            beam really named "Unknown" keeps its name.

    Returns:
        Any: The stated value, or None when neither the plan data nor a source beam states one.
        The caller then writes the attribute empty.
    """
    if stored is not None and stored != "" and (placeholder is None or stored != placeholder):
        return stored
    copied = beam_ds.get(keyword)
    return None if copied in (None, "") else copied


def _required_number(beam: dict, key: str, beam_number: int) -> float:
    """Return a per-beam number the RTPLAN cannot be written without.

    Args:
        beam (dict): One entry of ``plan_info["BeamSequence"]``.
        key (str): Key of the value in the beam dict (e.g. ``"BeamLimitingDeviceAngle"``).
        beam_number (int): Beam number, for the message.

    Returns:
        float: The stated value.

    Raises:
        ValueError: If the value is not stated or is not a finite number (the reader always
            stores these values, so a beam without one is incomplete).
    """
    stored = beam.get(key)
    if stored is None:
        raise ValueError(
            f"Beam {beam_number}: {key} is not stated in the plan data. It is required to "
            "write the beam and is not invented."
        )
    value = float(stored)
    if not np.isfinite(value):
        raise ValueError(f"Beam {beam_number}: {key} is not a finite number ({stored!r}).")
    return value


def _stated_isocenter(beam: dict, beam_number: int) -> list[float]:
    """Return the beam's isocenter in patient coordinates (mm).

    Args:
        beam (dict): One entry of ``plan_info["BeamSequence"]``.
        beam_number (int): Beam number, for the message.

    Returns:
        list[float]: The three coordinates as stated.

    Raises:
        ValueError: If no isocenter is stated, or it is not three finite numbers.
    """
    stored = beam.get("Isocenter")
    if stored is None:
        raise ValueError(
            f"Beam {beam_number}: Isocenter is not stated in the plan data. It is a position "
            "in the patient coordinate system of the case and is not invented."
        )
    values = [float(v) for v in np.asarray(stored, dtype=float).reshape(-1)]
    if len(values) != 3 or not all(np.isfinite(values)):
        raise ValueError(
            f"Beam {beam_number}: Isocenter must be three finite numbers, got {stored!r}."
        )
    return values


def _fractions_to_write(plan_info: dict, fraction_group: Dataset) -> int | None:
    """Return the number of fractions to write, if the plan states one.

    Args:
        plan_info (dict): The plan dict being written.
        fraction_group (Dataset): The fraction group being built (carries the source value
            when the plan still has its source DICOM).

    Returns:
        int | None: The stated number of fractions, or None when neither the plan data nor a
        source plan states one. The attribute is then written empty (Type 2), with a warning.

    Raises:
        ValueError: If the stated value is not a whole, non-negative number.
    """
    stored = plan_info.get("Fractions")
    if stored is None:
        copied = fraction_group.get("NumberOfFractionsPlanned")
        if copied not in (None, ""):
            return int(copied)
        logger.warning(
            "The plan data states no number of fractions; NumberOfFractionsPlanned is written "
            "empty (it is not invented)."
        )
        return None
    value = float(stored)
    if not np.isfinite(value) or not value.is_integer() or value < 0:
        raise ValueError(
            f"Fractions must be a whole, non-negative number to be written, got {stored!r}."
        )
    return int(value)


#: Dose reference structure types that name an ROI of the structure set (PS3.3 C.8.8.10).
_ROI_STRUCTURE_TYPES = frozenset({"POINT", "VOLUME"})
#: Structure type of a dose reference that names a clinical site, without ROI or coordinates.
_SITE_STRUCTURE_TYPE = "SITE"


def _written_roi_numbers(struct: Dataset) -> set[int]:
    """Return the ROI numbers of the structure set the plan is written alongside.

    Args:
        struct (Dataset): The referenced RTSTRUCT.

    Returns:
        set[int]: Every ``ROINumber`` of its ``StructureSetROISequence`` (empty if none).
    """
    rois = getattr(struct, "StructureSetROISequence", None) or []
    return {int(roi.ROINumber) for roi in rois if "ROINumber" in roi}


def _build_dose_references(prescriptions: list[dict], roi_numbers: set[int]) -> list[Dataset]:
    """Build the ``DoseReferenceSequence`` items for the prescriptions the plan data states.

    One ``TARGET`` item per entry of ``plan_info["Prescriptions"]`` (the reader stores target
    dose references only). Number, structure type, ROI number and prescribed dose are written
    as stated; nothing else is added (no UID, no description), and a dose that is not stated
    is left out.

    An entry that cannot be valid as stated is written as a ``SITE`` reference, which needs
    neither an ROI nor coordinates, so that its prescribed dose is kept; a warning says so:

    * a ``POINT`` / ``VOLUME`` entry whose ROI number is missing or is not in the structure
      set written alongside (e.g. a target that the ROI map leaves out);
    * a ``COORDINATES`` entry (the point coordinates are not carried by the plan data).

    Args:
        prescriptions (list[dict]): Entries with the keys ``dose_reference_number``,
            ``structure_type``, ``referenced_roi_number`` and ``dose``.
        roi_numbers (set[int]): ROI numbers present in the referenced structure set.

    Returns:
        list[Dataset]: The items to write, in the stored order (empty for no prescription).

    Raises:
        ValueError: If an entry has no number or no structure type, a number occurs twice, or
            a dose is negative or not a finite number.
    """
    items: list[Dataset] = []
    seen: set[int] = set()
    for index, entry in enumerate(prescriptions):
        stored_number = entry.get("dose_reference_number")
        if stored_number is None:
            raise ValueError(
                f"Prescription {index}: dose_reference_number is not stated. It identifies the "
                "dose reference (Type 1) and is not invented."
            )
        number = int(stored_number)
        if number in seen:
            raise ValueError(
                f"Prescription {index}: dose_reference_number {number} occurs twice. Dose "
                "reference numbers must be unique within an RTPLAN."
            )
        seen.add(number)
        stored_type = entry.get("structure_type")
        if stored_type is None or str(stored_type).strip() == "":
            raise ValueError(
                f"Prescription {index} (dose reference {number}): structure_type is not "
                "stated. It is required (Type 1) and is not invented."
            )
        structure_type = str(stored_type)
        stored_roi = entry.get("referenced_roi_number")
        roi_number = None if stored_roi is None else int(stored_roi)

        if roi_number is not None and roi_number not in roi_numbers:
            logger.warning(
                "Dose reference %s: its ROI number %s is not in the structure set written "
                "alongside (the ROI was not written, e.g. it is not in the ROI map). The ROI "
                "link is left out.",
                number,
                roi_number,
            )
            roi_number = None
        if structure_type in _ROI_STRUCTURE_TYPES and roi_number is None:
            logger.warning(
                "Dose reference %s: stated as %s but without a usable ROI; written as %s so "
                "that the prescribed dose is kept.",
                number,
                structure_type,
                _SITE_STRUCTURE_TYPE,
            )
            structure_type = _SITE_STRUCTURE_TYPE
        elif structure_type == "COORDINATES":
            logger.warning(
                "Dose reference %s: stated as COORDINATES, but the point coordinates are not "
                "carried by the plan data; written as %s so that the prescribed dose is kept.",
                number,
                _SITE_STRUCTURE_TYPE,
            )
            structure_type = _SITE_STRUCTURE_TYPE

        item = Dataset()
        item.DoseReferenceNumber = number
        item.DoseReferenceStructureType = structure_type
        item.DoseReferenceType = "TARGET"
        if roi_number is not None:
            item.ReferencedROINumber = roi_number
        stored_dose = entry.get("dose")
        if stored_dose is not None:
            dose = float(stored_dose)
            if not np.isfinite(dose) or dose < 0:
                raise ValueError(
                    f"Prescription {index} (dose reference {number}): the prescribed dose "
                    f"must be a finite, non-negative number, got {stored_dose!r}."
                )
            item.TargetPrescriptionDose = dose
        items.append(item)
    return items


def _warn_about_dangling_roi_links(dose_references: list[Dataset], roi_numbers: set[int]) -> None:
    """Warn about copied dose references whose ROI is not in the written structure set.

    A plan that still has its source DICOM keeps the source's dose references unchanged. If the
    structure set written alongside lacks an ROI one of them names, that link points nowhere;
    the entry is left as the source states it and the mismatch is reported.

    Args:
        dose_references (list[Dataset]): The copied ``DoseReferenceSequence`` items.
        roi_numbers (set[int]): ROI numbers present in the referenced structure set.
    """
    for item in dose_references:
        roi_number = getattr(item, "ReferencedROINumber", None)
        if roi_number is not None and int(roi_number) not in roi_numbers:
            logger.warning(
                "Dose reference %s of the source plan names ROI number %s, which is not in "
                "the structure set written alongside. The entry is kept as the source states "
                "it, so this link does not resolve.",
                getattr(item, "DoseReferenceNumber", "?"),
                int(roi_number),
            )


def _stored_leaf_boundaries(
    beam: dict, bld_type: str, leaf_pairs: int, beam_number: int
) -> list[float] | None:
    """Return the leaf position boundaries stored for one multi-leaf device, if any.

    The boundaries are a property of the collimator and cannot be derived from the leaf
    positions, so they are taken from the beam dict only (as loaded from the source plan).

    Args:
        beam (dict): One entry of ``plan_info["BeamSequence"]``.
        bld_type (str): The multi-leaf device type (``"MLCX"`` or ``"MLCY"``).
        leaf_pairs (int): Number of leaf pairs of the device.
        beam_number (int): Beam number, for the messages.

    Returns:
        list[float] | None: The stored boundaries, or None when the beam dict states none for
        this device (a plan.json written before they were stored, or a generated plan). The
        caller then writes the attribute empty.

    Raises:
        ValueError: If the stored boundaries are not a ``{device type: list}`` mapping, are
            not all finite, or their number is not ``leaf_pairs + 1``.
    """
    stored_all = beam.get("LeafPositionBoundaries")
    if stored_all is not None and not isinstance(stored_all, dict):
        raise ValueError(
            f"Beam {beam_number}: LeafPositionBoundaries must map a device type to its list of "
            f"boundaries, got {type(stored_all).__name__}."
        )
    stored = None if stored_all is None else stored_all.get(bld_type)
    if stored is None:
        logger.warning(
            "Beam %s: no leaf position boundaries are stored for %s; LeafPositionBoundaries is "
            "written empty. The leaf widths of this collimator are not in the plan data and "
            "are not invented, so the written plan does not define the aperture on its own.",
            beam_number,
            bld_type,
        )
        return None
    boundaries = [float(v) for v in stored]
    if len(boundaries) != leaf_pairs + 1:
        raise ValueError(
            f"Beam {beam_number}: {bld_type} has {leaf_pairs} leaf pairs but "
            f"{len(boundaries)} stored leaf position boundaries; {leaf_pairs + 1} are required "
            "(one more than the number of leaf pairs)."
        )
    if not all(np.isfinite(boundaries)):
        raise ValueError(
            f"Beam {beam_number}: the stored {bld_type} leaf position boundaries contain a "
            "value that is not a finite number."
        )
    return boundaries


def _build_beam_dataset(
    beam: dict, beam_idx: int, base_beam_ds: Dataset | None, leaf_pairs_fallback: int
) -> tuple[Dataset, int]:
    """Build a single DICOM BeamDataset from a plan_info beam dict.

    Args:
        beam (dict): One entry of ``plan_info["BeamSequence"]``.
        beam_idx (int): Zero-based position of the beam in that list (used for the
            beam number only when the dict carries none).
        base_beam_ds (Dataset | None): The matching source beam to deep-copy, or None to
            build the beam from scratch.
        leaf_pairs_fallback (int): Leaf-pair count to assume when neither the source beam
            nor the dict provides one.

    Returns:
        tuple[Dataset, int]: The built beam dataset and its leaf-pair count.
    """
    beam_ds = deepcopy(base_beam_ds) if base_beam_ds is not None else Dataset()

    beam_ds.BeamNumber = _resolve_beam_number(beam, beam_idx)
    # Optional (Type 3): the name as stated, else the copied source beam's, else omitted.
    beam_name = _stated_or_copied(beam.get("BeamName"), beam_ds, "BeamName", placeholder=None)
    if beam_name is not None:
        beam_ds.BeamName = str(beam_name)
    elif "BeamName" in beam_ds:
        del beam_ds.BeamName
    beam_number = int(beam_ds.BeamNumber)
    beam_type = beam.get("BeamType")
    if beam_type is None or str(beam_type).strip() == "":
        raise ValueError(
            f"Beam {beam_number}: BeamType is not stated in the plan data. It is required in "
            "an RTPLAN (Type 1) and is not invented."
        )
    beam_ds.BeamType = str(beam_type)
    # Stated in the first control point; resolved here so an incomplete beam fails before
    # anything is built.
    isocenter = _stated_isocenter(beam, beam_number)
    collimator_angle = _required_number(beam, "BeamLimitingDeviceAngle", beam_number)

    # Attributes that may be empty when unknown (RadiationType and TreatmentMachineName are
    # Type 2; SourceAxisDistance is Type 3, where empty means the same as absent, PS3.5 7.4.5).
    # Each is the stated value, else the copied source beam's, else empty.
    written_empty = []
    radiation_type = _stated_or_copied(beam.get("RadiationType"), beam_ds, "RadiationType")
    beam_ds.RadiationType = None if radiation_type is None else str(radiation_type)
    machine_name = _stated_or_copied(
        beam.get("TreatmentMachineName"), beam_ds, "TreatmentMachineName"
    )
    beam_ds.TreatmentMachineName = None if machine_name is None else str(machine_name)
    source_axis_distance = _stated_or_copied(
        beam.get("SourceAxisDistance"), beam_ds, "SourceAxisDistance"
    )
    if source_axis_distance is not None:
        source_axis_distance = float(source_axis_distance)
        if not np.isfinite(source_axis_distance) or source_axis_distance <= 0:
            raise ValueError(
                f"Beam {beam_number}: SourceAxisDistance must be a positive number, got "
                f"{beam.get('SourceAxisDistance')!r}."
            )
    beam_ds.SourceAxisDistance = source_axis_distance
    for keyword, value in (
        ("RadiationType", radiation_type),
        ("TreatmentMachineName", machine_name),
        ("SourceAxisDistance", source_axis_distance),
    ):
        if value is None:
            written_empty.append(keyword)
    if written_empty:
        logger.warning(
            "Beam %s: not stated in the plan data and written empty (not invented): %s.",
            beam_number,
            ", ".join(written_empty),
        )
    beam_ds.TreatmentDeliveryType = "TREATMENT"
    # Optional (Type 3): the unit of BeamMeterset as stated, else the copied source beam's,
    # else omitted (not assumed to be MU).
    dosimeter_unit = _stated_or_copied(
        beam.get("PrimaryDosimeterUnit"), beam_ds, "PrimaryDosimeterUnit", placeholder=None
    )
    if dosimeter_unit is not None:
        beam_ds.PrimaryDosimeterUnit = str(dosimeter_unit)
    else:
        if "PrimaryDosimeterUnit" in beam_ds:
            del beam_ds.PrimaryDosimeterUnit
        logger.warning(
            "Beam %s: the plan data states no PrimaryDosimeterUnit; the tag is left out, so "
            "the written plan does not state the unit of the beam meterset.",
            beam_number,
        )
    # Fluence mode (optional, Type 3): as stated by the plan data, else what the copied source
    # beam carries, else no sequence (not assumed to be STANDARD).
    fluence_mode = _fluence_mode_item(beam, beam_number)
    if fluence_mode is not None:
        beam_ds.PrimaryFluenceModeSequence = [fluence_mode]

    # Wedges, compensators, bolus and blocks are not held by the plan model, so the beam is
    # written without any: the count is 0 and a list copied from the source beam is removed
    # with it (a count of 0 next to a populated list would contradict itself). The control
    # points are rebuilt below, so their wedge positions are not written either.
    removed = []
    for name, count_keyword, sequence_keyword in BEAM_ACCESSORIES:
        if sequence_keyword in beam_ds:
            if len(beam_ds[sequence_keyword].value or []) > 0:
                removed.append(name)
            del beam_ds[sequence_keyword]
        setattr(beam_ds, count_keyword, 0)
    if removed:
        logger.warning(
            "Beam %s: the source beam carries %s; the plan model does not hold these and the "
            "beam is written WITHOUT them.",
            beam_number,
            ", ".join(removed),
        )

    # Determine leaf pairs from base dataset or beam dict.
    leaf_pairs = leaf_pairs_fallback
    if hasattr(beam_ds, "BeamLimitingDeviceSequence"):
        for device in beam_ds.BeamLimitingDeviceSequence:
            if device.RTBeamLimitingDeviceType == "MLCX" and hasattr(
                device, "NumberOfLeafJawPairs"
            ):
                leaf_pairs = int(device.NumberOfLeafJawPairs)
                break
    if leaf_pairs == 0:
        leaf_pairs = int(beam.get("LeafPairs", 0) or 0)

    # The beam-limiting devices present in this beam (canonical order), from stored data.
    # A device serialized as None is absent (e.g. a plan without ASYMX).
    present_bld = {}
    for bld_type in CANONICAL_BLD_TYPES:
        series = beam.get(bld_type)
        if series is not None:
            present_bld[bld_type] = series

    # Build a BeamLimitingDeviceSequence only when none is copied from the source: one
    # device definition per present device.
    if not hasattr(beam_ds, "BeamLimitingDeviceSequence") or not beam_ds.BeamLimitingDeviceSequence:
        device_seq = []
        for bld_type in present_bld:
            device_ds = Dataset()
            device_ds.RTBeamLimitingDeviceType = bld_type
            if bld_type in _MLC_BLD_TYPES:
                device_ds.NumberOfLeafJawPairs = leaf_pairs
                # Type 2C for a multi-leaf device (PS3.3 C.8.8.14): the stored boundaries,
                # or empty when unknown.
                device_ds.LeafPositionBoundaries = _stored_leaf_boundaries(
                    beam, bld_type, leaf_pairs, int(beam_ds.BeamNumber)
                )
            else:
                device_ds.NumberOfLeafJawPairs = 1
            device_seq.append(device_ds)
        beam_ds.BeamLimitingDeviceSequence = device_seq

    gantry_angles = beam.get("GantryAngles", [])
    meterset_weights = beam.get("CumulativeMetersetWeights", [])
    source_to_surface = beam.get("SourceToSurfaceDistances", [None] * len(gantry_angles))
    num_cps = int(beam.get("NumberOfControlPoints", len(gantry_angles)))
    # The final cumulative weight is the last control point's weight (PS3.3 C.8.8.14);
    # 1.0 for normalised weights, but taken from the data so other scales stay consistent.
    # Inactive padding (a pinned interpolation window) is not part of the delivery.
    cp_indices = _control_points_to_write(beam, num_cps, int(beam_ds.BeamNumber))
    cp_indices = _in_delivery_order(
        cp_indices, meterset_weights, gantry_angles, int(beam_ds.BeamNumber)
    )
    written_weights = [float(meterset_weights[i]) for i in cp_indices]
    beam_ds.FinalCumulativeMetersetWeight = written_weights[-1] if written_weights else 1.0
    _require_complete_delivery(written_weights, int(beam_ds.BeamNumber))

    beam_ds.NumberOfControlPoints = len(cp_indices)
    beam_ds.ControlPointSequence = [Dataset() for _ in cp_indices]
    # None when the plan states no energy; the tag is then omitted.
    nominal_energy = _format_energy(beam.get("NominalBeamEnergy"))

    # cp_index numbers the written control points; source_index addresses the beam's lists.
    for cp_index, source_index in enumerate(cp_indices):
        cp_ds = beam_ds.ControlPointSequence[cp_index]
        cp_ds.ControlPointIndex = cp_index
        cp_ds.GantryAngle = float(gantry_angles[source_index])
        cp_ds.CumulativeMetersetWeight = float(meterset_weights[source_index])
        # The direction applies to the segment following a control point (PS3.3 C.8.8.14), so
        # the last control point, which no segment follows, states NONE.
        is_last = cp_index == len(cp_indices) - 1
        cp_ds.GantryRotationDirection = (
            "NONE" if is_last else (beam.get("GantryRotationDirection") or "NONE")
        )
        cp_ds.BeamLimitingDeviceRotationDirection = "NONE"

        cp_ds.BeamLimitingDevicePositionSequence = []

        # Write every present device at this CP from stored data. MLC types are banked via
        # _format_mlc_positions; jaw types write the flat two-value LeafJawPositions.
        for bld_type, series in present_bld.items():
            if source_index >= len(series):
                continue
            device_ds = Dataset()
            device_ds.RTBeamLimitingDeviceType = bld_type
            if bld_type in _MLC_BLD_TYPES:
                device_ds.LeafJawPositions = _format_mlc_positions(series[source_index], leaf_pairs)
            else:
                # A jaw pair is two positions; flatten, as older plan.json files nest
                # them as [[a, b]].
                device_ds.LeafJawPositions = [
                    float(v) for v in np.asarray(series[source_index], dtype=float).reshape(-1)
                ]
            cp_ds.BeamLimitingDevicePositionSequence.append(device_ds)

        if nominal_energy is not None:
            cp_ds.NominalBeamEnergy = nominal_energy
        if cp_index == 0:
            cp_ds.IsocenterPosition = isocenter
            cp_ds.BeamLimitingDeviceAngle = collimator_angle
            # DICOM requires a couch angle in the first control point; a beam that states
            # none is written with 0.
            cp_ds.PatientSupportAngle = float(beam.get("PatientSupportAngle") or 0.0)
            cp_ds.PatientSupportRotationDirection = "NONE"
            cp_ds.TableTopEccentricAngle = 0.0
            cp_ds.TableTopEccentricRotationDirection = "NONE"
            cp_ds.TableTopVerticalPosition = None
            cp_ds.TableTopLongitudinalPosition = None
            cp_ds.TableTopLateralPosition = None
            cp_ds.TableTopPitchRotationDirection = "NONE"
            cp_ds.TableTopPitchAngle = 0.0
            cp_ds.TableTopRollRotationDirection = "NONE"
            cp_ds.TableTopRollAngle = 0.0

        if source_to_surface[source_index] is not None:
            cp_ds.SourceToSurfaceDistance = float(source_to_surface[source_index])

    return beam_ds, leaf_pairs


def _remap_frame_of_reference(ds: Dataset, anchor_frame: str) -> None:
    """Recursively rewrite every FrameOfReferenceUID in a dataset to the anchor.

    Walks the dataset and all nested sequence items, so no FrameOfReferenceUID
    (top-level, ``ReferencedFrameOfReferenceSequence``, or any per-beam/per-item
    reference carried over from a deep-copied source plan) is left pointing at the
    source frame.

    Args:
        ds (Dataset): The dataset (or sequence item) to rewrite in place.
        anchor_frame (str): The case FrameOfReferenceUID to stamp everywhere.
    """
    for elem in ds:
        if elem.VR == "SQ":
            for item in elem.value:
                _remap_frame_of_reference(item, anchor_frame)
        elif elem.keyword == "FrameOfReferenceUID":
            elem.value = anchor_frame


def create_dicom_plan(
    plan: Plan,
    output_dir: str | Path,
    structure_set: str | Path | pydicom.dataset.FileDataset,
    study_instance_uid: str | None = None,
    frame_of_reference_uid: str | None = None,
    patient_id: str | None = None,
    patient_name: str | None = None,
    patient_sex: str | None = None,
    patient_birth_date: str | None = None,
    study_date: str | None = None,
    study_time: str | None = None,
) -> dict:
    """Create an RTPLAN DICOM file from a preprocessed plan handler.

    The plan always adopts the case's study, frame of reference and patient identity,
    also when a source plan (``plan.dcm_plan``) is deep-copied; every
    ``FrameOfReferenceUID`` in the copy is remapped to the case frame.

    Each identity value is the explicit argument if given (the orchestrator passes the
    shared case identity), otherwise the value from the referenced RTSTRUCT.

    Args:
        plan (Plan): Preprocessed plan handler.
        output_dir (str | Path): Directory to write ``generated_rtplan.dcm`` into.
        structure_set (str | Path | FileDataset): The referenced RTSTRUCT (path or
            already-read dataset); the plan references its SOP and, absent explicit
            args, derives the anchor identity from it.
        study_instance_uid (str | None): Anchor StudyInstanceUID; if None, taken
            from the RTSTRUCT.
        frame_of_reference_uid (str | None): Anchor FrameOfReferenceUID; if None,
            taken from the RTSTRUCT's ReferencedFrameOfReferenceSequence.
        patient_id (str | None): Anchor PatientID; if None, taken from the RTSTRUCT.
        patient_name (str | None): Anchor PatientName; if None, taken from the
            RTSTRUCT (or the source plan / "Unknown").
        patient_sex (str | None): Anchor PatientSex; if None, the deep-copied source
            plan's value is kept.
        patient_birth_date (str | None): Anchor PatientBirthDate; if None, the
            deep-copied source plan's value is kept.
        study_date (str | None): Anchor StudyDate of the case (an empty string writes the
            attribute empty). If None, the deep-copied value is kept, or the RTSTRUCT's
            for a plan without source DICOM.
        study_time (str | None): Anchor StudyTime, likewise.

    Returns:
        dict: The identity actually written, for downstream cross-reference
        (RTDOSE): keys ``study_instance_uid``, ``series_instance_uid``,
        ``sop_instance_uid``, ``frame_of_reference_uid`` and ``patient_id``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    struct = (
        structure_set
        if isinstance(structure_set, pydicom.dataset.FileDataset)
        else pydicom.dcmread(structure_set, force=True)
    )

    plan_info = plan.processed_plan_info if plan.processed_plan_info else plan.plan_info

    if "BeamSequence" not in plan_info or not plan_info["BeamSequence"]:
        raise ValueError("Plan must be preprocessed before RTPLAN generation.")

    beam_seq_data = plan_info["BeamSequence"]
    num_beams = len(beam_seq_data)

    now = datetime.now()
    # Resolve the anchor identity: explicit arg -> derived from the RTSTRUCT (which
    # inherited the CT identity). The plan itself is a new object -> fresh SOP/Series.
    anchor_study = study_instance_uid if study_instance_uid is not None else struct.StudyInstanceUID
    anchor_frame = (
        frame_of_reference_uid
        if frame_of_reference_uid is not None
        else struct.ReferencedFrameOfReferenceSequence[0].FrameOfReferenceUID
    )
    anchor_patient_id = (
        patient_id if patient_id is not None else getattr(struct, "PatientID", "Unknown")
    )
    sop_instance_uid = generate_uid()
    series_uid = generate_uid()

    filename = output_dir / "generated_rtplan.dcm"
    base_plan = plan.dcm_plan

    if base_plan is not None:
        file_ds = deepcopy(base_plan)
        if not hasattr(file_ds, "file_meta") or file_ds.file_meta is None:
            file_ds.file_meta = FileMetaDataset()
        file_ds.file_meta.MediaStorageSOPClassUID = pydicom.uid.RTPlanStorage
        file_ds.file_meta.MediaStorageSOPInstanceUID = sop_instance_uid
        file_ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_ds.file_meta.ImplementationClassUID = generate_uid()
    else:
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = pydicom.uid.RTPlanStorage
        file_meta.MediaStorageSOPInstanceUID = sop_instance_uid
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.ImplementationClassUID = generate_uid()

        file_ds = FileDataset(
            filename_or_obj=str(filename),
            dataset={},
            file_meta=file_meta,
            preamble=b"\0" * 128,
            is_implicit_VR=False,
            is_little_endian=True,
        )

    if base_plan is None:
        file_ds.PatientBirthDate = getattr(struct, "PatientBirthDate", "")
        file_ds.PatientSex = getattr(struct, "PatientSex", "")
        file_ds.StudyDate = getattr(struct, "StudyDate", now.strftime("%Y%m%d"))
        file_ds.StudyTime = getattr(struct, "StudyTime", now.strftime("%H%M%S.%f"))
        file_ds.StudyID = getattr(struct, "StudyID", "1")
        file_ds.SeriesNumber = getattr(struct, "SeriesNumber", "1")
        file_ds.SeriesDescription = "Generated RT Plan"
        file_ds.Modality = "RTPLAN"
        file_ds.SeriesDate = now.strftime("%Y%m%d")
        file_ds.SeriesTime = now.strftime("%H%M%S.%f")

    # Apply the case identity also to a deep-copied source plan, so the plan lands in
    # the same case as CT/RTSTRUCT.
    file_ds.StudyInstanceUID = anchor_study
    file_ds.FrameOfReferenceUID = anchor_frame
    file_ds.PatientID = anchor_patient_id
    if patient_name is not None:
        file_ds.PatientName = patient_name
    elif hasattr(struct, "PatientName"):
        file_ds.PatientName = struct.PatientName
    elif not hasattr(file_ds, "PatientName"):
        file_ds.PatientName = "Unknown"

    # PatientSex/PatientBirthDate: stamp them when supplied, otherwise keep what the
    # deep-copied source plan carries.
    if patient_sex is not None:
        file_ds.PatientSex = patient_sex
    if patient_birth_date is not None:
        file_ds.PatientBirthDate = patient_birth_date
    # StudyDate/StudyTime belong to the study, like its UID: one value for every object
    # written into it.
    if study_date is not None:
        file_ds.StudyDate = study_date
    if study_time is not None:
        file_ds.StudyTime = study_time

    file_ds.SeriesInstanceUID = series_uid
    file_ds.SOPClassUID = pydicom.uid.RTPlanStorage
    file_ds.SOPInstanceUID = sop_instance_uid

    plan_name = (
        plan_info.get("PlanName")
        or plan_info.get("Planname")
        or plan_info.get("PlanLabel")
        or "Generated RT Plan"
    )
    file_ds.RTPlanLabel = plan_name
    file_ds.RTPlanName = plan_name
    file_ds.RTPlanDate = now.strftime("%Y%m%d")
    file_ds.RTPlanTime = now.strftime("%H%M%S.%f")
    file_ds.RTPlanGeometry = "PATIENT"

    # Build all beams.
    base_beam_datasets = (
        list(base_plan.BeamSequence)
        if base_plan is not None and hasattr(base_plan, "BeamSequence")
        else []
    )
    # Each written beam keeps its source BeamNumber and its source beam is found by that
    # number (the source BeamSequence may also hold setup beams). A beam dict without a
    # stored number falls back to positional pairing.
    beam_numbers = [_resolve_beam_number(beam, idx) for idx, beam in enumerate(beam_seq_data)]
    if len(set(beam_numbers)) != len(beam_numbers):
        raise ValueError(
            f"Duplicate BeamNumber in the plan to write: {beam_numbers}. Beam numbers must be "
            "unique within an RTPLAN."
        )
    base_beams_by_number = {
        int(base_beam.BeamNumber): base_beam
        for base_beam in base_beam_datasets
        if "BeamNumber" in base_beam
    }
    leaf_pairs_global = 0
    built_beams = []
    for beam_idx, beam_data in enumerate(beam_seq_data):
        base_beam_ds: Dataset | None
        if beam_data.get("BeamNumber") is not None:
            base_beam_ds = base_beams_by_number.get(beam_numbers[beam_idx])
        else:
            base_beam_ds = (
                base_beam_datasets[beam_idx] if beam_idx < len(base_beam_datasets) else None
            )
        beam_ds, leaf_pairs = _build_beam_dataset(
            beam_data, beam_idx, base_beam_ds, leaf_pairs_global
        )
        if leaf_pairs > leaf_pairs_global:
            leaf_pairs_global = leaf_pairs
        built_beams.append(beam_ds)

    file_ds.BeamSequence = built_beams

    # FractionGroupSequence: one entry per beam in ReferencedBeamSequence.
    if not hasattr(file_ds, "FractionGroupSequence") or not file_ds.FractionGroupSequence:
        file_ds.FractionGroupSequence = [Dataset()]
    fg = file_ds.FractionGroupSequence[0]
    fg.FractionGroupNumber = 1
    fg.NumberOfFractionsPlanned = _fractions_to_write(plan_info, fg)
    fg.NumberOfBeams = num_beams
    fg.NumberOfBrachyApplicationSetups = 0
    fg.ReferencedBeamSequence = []
    for beam_idx, beam_data in enumerate(beam_seq_data):
        ref_beam = Dataset()
        ref_beam.ReferencedBeamNumber = beam_numbers[beam_idx]
        meterset = _required_number(beam_data, "BeamMeterset", beam_numbers[beam_idx])
        if meterset < 0:
            raise ValueError(
                f"Beam {beam_numbers[beam_idx]}: BeamMeterset must not be negative, got {meterset}."
            )
        ref_beam.BeamMeterset = meterset
        fg.ReferencedBeamSequence.append(ref_beam)

    file_ds.PatientSetupSequence = _build_patient_setups(beam_seq_data, built_beams)

    # Prescriptions. A plan with its source DICOM keeps the copied DoseReferenceSequence
    # (targets and organs at risk); a plan built from its plan data alone gets the stored
    # target prescriptions back.
    roi_numbers = _written_roi_numbers(struct)
    if base_plan is not None:
        _warn_about_dangling_roi_links(
            list(getattr(file_ds, "DoseReferenceSequence", None) or []), roi_numbers
        )
    else:
        dose_references = _build_dose_references(
            list(plan_info.get("Prescriptions") or []), roi_numbers
        )
        if dose_references:
            file_ds.DoseReferenceSequence = dose_references

    file_ds.ReferencedStructureSetSequence = [Dataset()]
    file_ds.ReferencedStructureSetSequence[0].ReferencedSOPClassUID = struct.SOPClassUID
    file_ds.ReferencedStructureSetSequence[0].ReferencedSOPInstanceUID = struct.SOPInstanceUID
    file_ds.ApprovalStatus = "UNAPPROVED"

    # Remap every FrameOfReferenceUID carried over from the source plan (including inside
    # the BeamSequence) to the case frame.
    _remap_frame_of_reference(file_ds, anchor_frame)

    file_ds.save_as(str(filename), enforce_file_format=True)

    return {
        "study_instance_uid": str(anchor_study),
        "series_instance_uid": str(series_uid),
        "sop_instance_uid": str(sop_instance_uid),
        "frame_of_reference_uid": str(anchor_frame),
        "patient_id": str(anchor_patient_id),
    }


if __name__ == "__main__":
    data_path = "tests/example_data/dicom/MrAlderson"
    plan_handler = Plan.from_dicom(dicom_path=Path(data_path))[0]
    plan_handler.preprocess(
        interpolate=False, config_path=Path("src/pyconvert/configs/config_small.json")
    )

    structure_set_path = Path("tests/example_data/tmp/GeneAlderson/generated_rtstruct.dcm")

    create_dicom_plan(
        plan=plan_handler,
        output_dir=Path("tests/example_data/tmp/GeneAlderson/"),
        structure_set=structure_set_path,
    )
