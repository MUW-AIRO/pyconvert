"""Adapters that turn a Case into the viewer's data bundles.

Excluded from mypy checking (see ``pyproject.toml``).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

from pyconvert.case import Case
from pyconvert.constants import Modality
from pyconvert.handlers.plan.control_point import leaf_row_edges
from pyconvert.uid.nifti import read_uid_extension
from pyconvert.visualizer.models import (
    DosePlanSelection,
    DoseVolume,
    PlanBeam,
    PlanControlPoint,
    PlanTimeline,
    ViewerDataBundle,
    Volume3D,
)

logger = logging.getLogger(__name__)


def _nifti_to_volume(path: Path, name: str) -> Volume3D:
    img = nib.load(str(path))
    data = np.asarray(img.dataobj, dtype=np.float32)
    affine = img.affine
    # The pipeline writes NIfTI with an LPS->RAS affine (X/Y negated; see
    # create_nifti_affine). Undo that to match the DICOM path (from_case): positive
    # spacing and an LPS origin. The data array is stored unflipped.
    spacing = np.abs(np.diag(affine)[:3]).astype(np.float32)
    origin = affine[:3, 3].astype(np.float32)
    origin[0] = -origin[0]  # RAS -> LPS
    origin[1] = -origin[1]
    return Volume3D(data=data, spacing_mm=spacing, origin_mm=origin, name=name)


def _color_for_name(name: str) -> tuple[int, int, int]:
    seed = sum(ord(c) for c in name)
    r = (97 * seed + 59) % 200 + 40
    g = (57 * seed + 127) % 200 + 40
    b = (19 * seed + 211) % 200 + 40
    return int(r), int(g), int(b)


def _resample_to_ct(dose: Volume3D, ct: Volume3D) -> Volume3D:
    """Resample ``dose`` onto ``ct``'s voxel grid using trilinear interpolation."""
    ox, oy, oz = np.asarray(ct.origin_mm, dtype=np.float64)
    sx, sy, sz = np.asarray(ct.spacing_mm, dtype=np.float64)
    dox, doy, doz = np.asarray(dose.origin_mm, dtype=np.float64)
    dsx, dsy, dsz = np.asarray(dose.spacing_mm, dtype=np.float64)
    nx, ny, nz = ct.data.shape

    xi, yi, zi = np.arange(nx), np.arange(ny), np.arange(nz)
    xg, yg, zg = np.meshgrid(xi, yi, zi, indexing="ij")
    coords = [
        ((ox + xg * sx) - dox) / dsx,
        ((oy + yg * sy) - doy) / dsy,
        ((oz + zg * sz) - doz) / dsz,
    ]
    resampled = (
        map_coordinates(
            dose.data.astype(np.float32),
            [c.ravel() for c in coords],
            order=1,
            mode="constant",
            cval=0.0,
        )
        .reshape(nx, ny, nz)
        .astype(np.float32)
    )
    from pyconvert.visualizer.models import Volume3D as _V3D

    return _V3D(data=resampled, spacing_mm=ct.spacing_mm, origin_mm=ct.origin_mm, name=dose.name)


def _to_np(data: Any) -> np.ndarray:
    arr = np.asarray(data)
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3D array, got shape {arr.shape}")
    return arr


def _extract_uid_suffix(filename: str, prefix: str, ext: str) -> str | None:
    if not filename.startswith(prefix) or not filename.endswith(ext):
        return None
    core = filename[: -len(ext)]
    parts = core.split("_")
    if len(parts) >= 3:
        return "_".join(parts[2:])
    return None


def _extract_dose_key(filename: str) -> str:
    core = filename.removesuffix(".nii.gz")
    parts = core.split("_")
    if len(parts) >= 2:
        return parts[1]
    return "0"


def _mlcx_boundaries(beam: dict, num_leaf_pairs: int | None = None) -> np.ndarray | None:
    """Return a beam's MLCX leaf position boundaries, if its plan data holds usable ones.

    Args:
        beam: One beam dict of the plan data (``LeafPositionBoundaries`` maps a device type to
            its boundaries in mm).
        num_leaf_pairs: Number of leaf pairs of the beam's control points. When given, the
            boundaries must fit it; boundaries that do not are reported and not returned, so
            the view never has to draw from a layout that contradicts the leaf positions.

    Returns:
        np.ndarray | None: The boundaries, or None when the beam holds none (plan data written
        before they were stored, or a plan that states none) or holds unusable ones.
    """
    stored = beam.get("LeafPositionBoundaries")
    values = stored.get("MLCX") if isinstance(stored, dict) else None
    if values is None:
        return None
    boundaries = np.asarray(values, dtype=np.float32)
    if num_leaf_pairs is not None:
        try:
            leaf_row_edges(num_leaf_pairs, 1, boundaries)
        except ValueError as error:
            logger.warning(
                "Beam %s: its stored leaf position boundaries cannot be used for the "
                "beam's-eye view (%s)",
                beam.get("BeamNumber", "?"),
                error,
            )
            return None
    return boundaries


#: Plan-data keys a jaw pair may be stored under: asymmetric first, then symmetric.
_Y_JAW_KEYS = ("ASYMY", "Y")
_X_JAW_KEYS = ("ASYMX", "X")


def _jaw_series(beam: dict, keys: tuple[str, ...]) -> list | None:
    """Return a beam's per-control-point positions of one jaw pair, if it has that pair.

    A plan states a jaw pair either as asymmetric (``ASYMX`` / ``ASYMY``) or as symmetric
    (``X`` / ``Y``); the plan data holds the other key as None. Both describe two jaw positions
    per control point, so the viewer treats them alike.

    Args:
        beam: One beam dict of the plan data.
        keys: The keys the pair may be stored under, in order of preference.

    Returns:
        list | None: The positions per control point, or None when the beam has no such jaws.
    """
    for key in keys:
        series = beam.get(key)
        if series is not None:
            return list(series)
    return None


def _control_point_positions(control_points: list, key: str) -> list | None:
    """Return one device's positions over a beam's control-point handlers, if all hold it.

    Args:
        control_points: ``ControlPoint`` handlers of one beam (each with ``position_data``).
        key: Device key (e.g. ``"ASYMY"``).

    Returns:
        list | None: The positions per control point as lists, or None when the device is
        absent (a beam either has a device at every control point or not at all).
    """
    if not control_points or any(key not in cp.position_data for cp in control_points):
        return None
    return [np.asarray(cp.position_data[key]).tolist() for cp in control_points]


def _build_plan_from_beam_sequence(beam_seq: list[dict]) -> PlanTimeline | None:
    if not beam_seq:
        return None

    beams: list[PlanBeam] = []
    without_boundaries: list[int] = []
    for beam_idx, beam in enumerate(beam_seq):
        angles = beam.get("GantryAngles", [])
        cmw = beam.get("CumulativeMetersetWeights", [])
        leaf = beam.get("MLCX") or []
        y_jaws = _jaw_series(beam, _Y_JAW_KEYS)
        x_jaws = _jaw_series(beam, _X_JAW_KEYS)
        active = beam.get("IsActive", [True] * len(angles))
        coll = beam.get("CollimatorAngles")
        if coll is None:
            coll_scalar = beam.get("BeamLimitingDeviceAngle")
            coll = [coll_scalar] * len(angles) if coll_scalar is not None else [None] * len(angles)

        # A jaw pair the beam does not have does not limit the number of control points.
        lengths = [len(angles), len(cmw), len(leaf), len(active), len(coll)]
        lengths += [len(series) for series in (y_jaws, x_jaws) if series is not None]
        n = min(lengths)
        if n == 0:
            continue

        cps: list[PlanControlPoint] = []
        for i in range(n):
            cps.append(
                PlanControlPoint(
                    gantry_angle_deg=float(angles[i]),
                    cumulative_meterset_weight=float(cmw[i]),
                    leaf_positions_mm=np.asarray(leaf[i], dtype=np.float32),
                    asymy_mm=(
                        np.zeros(0, dtype=np.float32)
                        if y_jaws is None
                        else np.asarray(y_jaws[i], dtype=np.float32).reshape(-1)
                    ),
                    collimator_angle_deg=None if coll[i] is None else float(coll[i]),
                    is_active=bool(active[i]),
                    asymx_mm=(
                        None
                        if x_jaws is None
                        else np.asarray(x_jaws[i], dtype=np.float32).reshape(-1)
                    ),
                )
            )

        iso_raw = beam.get("Isocenter")
        iso = [float(v) for v in iso_raw] if iso_raw is not None and len(iso_raw) == 3 else None
        couch_angle = beam.get("PatientSupportAngle")
        patient_position = beam.get("PatientPosition")
        # plan.json files written before the position was stored as null hold the text
        # "Unknown" where the plan states none.
        if isinstance(patient_position, str) and patient_position.strip().lower() == "unknown":
            patient_position = None
        leaf_boundaries = _mlcx_boundaries(
            beam, num_leaf_pairs=int(cps[0].leaf_positions_mm.shape[0])
        )
        beams.append(
            PlanBeam(
                beam_number=int(beam.get("BeamNumber", beam_idx + 1)),
                beam_meterset=float(beam.get("BeamMeterset", 0.0)),
                gantry_rotation_direction=str(beam.get("GantryRotationDirection", "UNKNOWN")),
                nominal_energy=str(beam.get("NominalBeamEnergy") or "Unknown"),
                control_points=cps,
                isocenter_mm=iso,
                leaf_boundaries_mm=leaf_boundaries,
                patient_support_angle_deg=None if couch_angle is None else float(couch_angle),
                patient_position=None if not patient_position else str(patient_position),
            )
        )
        if leaf_boundaries is None:
            without_boundaries.append(beams[-1].beam_number)

    if without_boundaries:
        logger.warning(
            "Beam(s) %s: the plan data holds no leaf position boundaries, so the beam's-eye "
            "view draws every leaf with the same height. This is only right for a bank of "
            "equally wide leaves.",
            ", ".join(str(number) for number in without_boundaries),
        )
    return PlanTimeline(beams=beams) if beams else None


class VisualizerDataAdapter:
    """Converts raw ``Case`` objects or processed directories into ``ViewerDataBundle`` instances."""  # noqa: E501

    @staticmethod
    def from_case(
        case: Case, uid: str | None = None, use_preprocessed: bool = True
    ) -> ViewerDataBundle:
        """Build a ``ViewerDataBundle`` from a loaded ``Case``.

        Args:
            case: The RT case containing CT, structure, dose, and plan handlers.
            uid: Optional specific SOP Instance UID to select when multiple modalities exist.
            use_preprocessed: If ``True`` (default), use preprocessed ``grid_data`` arrays
                when available. Set to ``False`` to always use the original DICOM arrays,
                which is useful for inspecting raw data or when grids have not been
                resampled to a common space.

        Returns:
            A ``ViewerDataBundle`` ready for the visualizer.

        Raises:
            ValueError: If no CT, MR, or RTIMAGE handler can be found in the case.
        """
        image_handler = (
            case.get_handler(Modality.CT, uid=uid)
            or case.get_handler(Modality.MR, uid=uid)
            or case.get_handler(Modality.RTIMAGE, uid=uid)
        )
        if image_handler is None:
            raise ValueError("Case does not contain CT/MR/RTIMAGE handler.")

        if use_preprocessed and image_handler.grid_data is not None:
            ct_data = _to_np(image_handler.grid_data.data).astype(np.float32)
            spacing = np.asarray(image_handler.grid_data.voxel_size, dtype=np.float32)
            origin = np.asarray(image_handler.grid_data.voxel_origin, dtype=np.float32)
        else:
            ct_data = _to_np(image_handler.image_array).astype(np.float32)
            spacing = np.asarray(image_handler.input_voxel_size, dtype=np.float32)
            origin = np.asarray(image_handler.image_positions[0], dtype=np.float32)

        ct = Volume3D(data=ct_data, spacing_mm=spacing, origin_mm=origin, name="CT")

        masks: dict[str, Volume3D] = {}
        struct_handler = case.get_handler(Modality.RTSTRUCT, uid=uid)
        if struct_handler is not None:
            for struct in struct_handler.structures.values():
                roi_name = struct.name
                if use_preprocessed and struct.grid_data is not None:
                    m = _to_np(struct.grid_data.data).astype(np.uint8)
                    m_spacing = np.asarray(struct.grid_data.voxel_size, dtype=np.float32)
                    m_origin = np.asarray(struct.grid_data.voxel_origin, dtype=np.float32)
                else:
                    m = _to_np(struct.mask).astype(np.uint8)
                    m_spacing = spacing
                    m_origin = origin

                if m.shape != ct.data.shape:
                    continue

                masks[roi_name] = Volume3D(
                    data=m, spacing_mm=m_spacing, origin_mm=m_origin, name=roi_name
                )

        def _dose_from_handler(dose_handler) -> DoseVolume | None:
            if use_preprocessed and dose_handler.grid_data_dict:
                key = (
                    0
                    if 0 in dose_handler.grid_data_dict
                    else next(iter(dose_handler.grid_data_dict.keys()))
                )
                gd = dose_handler.grid_data_dict[key]
                d = _to_np(gd.data).astype(np.float32)
                d_spacing = np.asarray(gd.voxel_size, dtype=np.float32)
                d_origin = np.asarray(gd.voxel_origin, dtype=np.float32)
            else:
                key = (
                    0
                    if 0 in dose_handler.dose_distributions
                    else next(iter(dose_handler.dose_distributions.keys()))
                )
                d = _to_np(dose_handler.dose_distributions[key]).astype(np.float32)
                d_spacing = np.asarray(dose_handler.input_voxel_size, dtype=np.float32)
                d_origin = np.asarray(dose_handler.image_positions[0], dtype=np.float32)

            dose_vol = Volume3D(data=d, spacing_mm=d_spacing, origin_mm=d_origin, name="Dose")
            if dose_vol.data.shape != ct.data.shape:
                dose_vol = _resample_to_ct(dose_vol, ct)
            return DoseVolume(volume=dose_vol)

        def _plan_from_handler(plan_handler) -> PlanTimeline | None:
            if plan_handler.processed_plan_info.get("BeamSequence"):
                return _build_plan_from_beam_sequence(
                    plan_handler.processed_plan_info["BeamSequence"]
                )
            if getattr(plan_handler, "beam_sequence", None):
                beam_dicts = []
                for beam in plan_handler.beam_sequence:
                    cps = getattr(beam, "control_points", None)
                    if not cps:
                        continue
                    beam_dicts.append(
                        {
                            "BeamNumber": beam.beam_number,
                            "BeamMeterset": beam.beam_meterset,
                            "GantryRotationDirection": beam.gantry_rotation_direction,
                            "NominalBeamEnergy": beam.beam_info.get("NominalBeamEnergy", "Unknown"),
                            "GantryAngles": [float(cp.gantry_angle) for cp in cps],
                            "CumulativeMetersetWeights": [
                                float(cp.cumulative_meterset_weight) for cp in cps
                            ],
                            "MLCX": _control_point_positions(cps, "MLCX"),
                            "ASYMX": _control_point_positions(cps, "ASYMX"),
                            "ASYMY": _control_point_positions(cps, "ASYMY"),
                            "X": _control_point_positions(cps, "X"),
                            "Y": _control_point_positions(cps, "Y"),
                            "CollimatorAngles": [
                                float(
                                    getattr(
                                        cp,
                                        "BeamLimitingDeviceAngle",
                                        beam.beam_info.get("BeamLimitingDeviceAngle", 0.0),
                                    )
                                )
                                for cp in cps
                            ],
                            "IsActive": [bool(cp.is_active) for cp in cps],
                            "LeafPositionBoundaries": beam.beam_info.get("LeafPositionBoundaries"),
                            "PatientSupportAngle": beam.beam_info.get("PatientSupportAngle"),
                            "PatientPosition": beam.beam_info.get("PatientPosition"),
                            "Isocenter": [float(v) for v in beam.isocenter]
                            if beam.isocenter is not None
                            else None,
                        }
                    )
                return _build_plan_from_beam_sequence(beam_dicts)
            return None

        plans = case.get_handlers(Modality.RTPLAN)
        doses = case.get_handlers(Modality.RTDOSE)
        plan_map: dict[str, PlanTimeline] = {}
        selections: list[DosePlanSelection] = []

        for i, p in enumerate(plans):
            timeline = _plan_from_handler(p)
            plan_uid = getattr(getattr(p, "uid_set", None), "sop_instance_uid", None)
            if plan_uid and timeline is not None:
                plan_map[str(plan_uid)] = timeline
            if timeline is not None and not doses:
                selections.append(
                    DosePlanSelection(
                        key=f"plan:{plan_uid or i}",
                        label=f"Plan {i + 1}",
                        dose=None,
                        plan=timeline,
                    )
                )

        for i, d in enumerate(doses):
            dose_volume = _dose_from_handler(d)
            if dose_volume is None:
                continue
            ref = (
                d.referenced_uids.get("ReferencedRTPlanSOPInstanceUID")
                if hasattr(d, "referenced_uids")
                else None
            )
            if isinstance(ref, list):
                ref = ref[0] if ref else None
            timeline = plan_map.get(str(ref)) if ref is not None else None
            if timeline is None and plans:
                timeline = _plan_from_handler(plans[0])
            dose_uid = getattr(getattr(d, "uid_set", None), "sop_instance_uid", None)
            label = f"Dose {i + 1}"
            if ref:
                label += " + matched plan"
            selections.append(
                DosePlanSelection(
                    key=f"dose:{dose_uid or i}",
                    label=label,
                    dose=dose_volume,
                    plan=timeline,
                )
            )

        if not selections:
            dose_out = (
                _dose_from_handler(case.get_handler(Modality.RTDOSE, uid=uid))
                if case.get_handler(Modality.RTDOSE, uid=uid) is not None
                else None
            )
            plan_out = (
                _plan_from_handler(case.get_handler(Modality.RTPLAN, uid=uid))
                if case.get_handler(Modality.RTPLAN, uid=uid) is not None
                else None
            )
            return ViewerDataBundle(ct=ct, masks=masks, dose=dose_out, plan=plan_out)

        primary = selections[0]
        return ViewerDataBundle(
            ct=ct, masks=masks, dose=primary.dose, plan=primary.plan, selections=selections
        )

    @staticmethod
    def from_processed_directory(case_dir: Path) -> ViewerDataBundle:
        """Build a ``ViewerDataBundle`` from a preprocessed NIfTI case directory.

        Args:
            case_dir: Directory containing ``CT*.nii.gz``, ``mask_*.nii.gz``,
                ``Dose_*.nii.gz``, and ``plan*.json`` files.

        Returns:
            A ``ViewerDataBundle`` populated from the discovered files.

        Raises:
            FileNotFoundError: If no CT file is found in ``case_dir``.
        """
        case_dir = Path(case_dir)
        ct_paths = sorted(case_dir.glob("CT*.nii.gz"))
        if not ct_paths:
            raise FileNotFoundError(f"No CT*.nii.gz found in {case_dir}")

        ct_path = ct_paths[0]
        ct = _nifti_to_volume(ct_path, name="CT")

        masks: dict[str, Volume3D] = {}
        for mask_path in sorted(case_dir.glob("mask_*.nii.gz")):
            roi_name = mask_path.name.removeprefix("mask_").removesuffix(".nii.gz")
            volume = _nifti_to_volume(mask_path, name=roi_name)
            if volume.data.shape == ct.data.shape:
                masks[roi_name] = volume

        plan_paths = sorted(case_dir.glob("plan*.json"))
        plan_default: PlanTimeline | None = None
        plans_by_uid: dict[str, PlanTimeline] = {}
        plan_name_by_uid: dict[str, str] = {}
        for p in plan_paths:
            with open(p, encoding="utf-8") as f:
                plan_info = json.load(f)
            timeline = _build_plan_from_beam_sequence(plan_info.get("BeamSequence", []))
            if timeline is None:
                continue
            if p.name == "plan.json":
                plan_default = timeline

            uid = plan_info.get("_uid_set", {}).get("sop_instance_uid")
            if uid is None and p.name.startswith("plan_"):
                uid = p.name.removeprefix("plan_").removesuffix(".json")
            plan_name = plan_info.get("PlanName") or plan_info.get("PlanLabel")
            if uid:
                plans_by_uid[str(uid)] = timeline
                if plan_name:
                    plan_name_by_uid[str(uid)] = str(plan_name)

        selections: list[DosePlanSelection] = []
        matched_plan_uids: set[str] = set()
        dose_paths = sorted(case_dir.glob("Dose_*.nii.gz"))
        for _i, dp in enumerate(dose_paths):
            d = _nifti_to_volume(dp, name="Dose")
            if d.data.shape != ct.data.shape:
                # Native cases carry the dose on its own grid; resample it onto the CT
                # for display, as from_case() does.
                d = _resample_to_ct(d, ct)
            dose = DoseVolume(volume=d)

            _, refs = read_uid_extension(dp)
            ref_plan_uid = refs.get("ReferencedRTPlanSOPInstanceUID") if refs else None
            if isinstance(ref_plan_uid, list):
                ref_plan_uid = ref_plan_uid[0] if ref_plan_uid else None

            matched_plan = plans_by_uid.get(str(ref_plan_uid)) if ref_plan_uid is not None else None
            matched_plan_name = (
                plan_name_by_uid.get(str(ref_plan_uid)) if ref_plan_uid is not None else None
            )
            if matched_plan is None:
                fallback_uid = _extract_uid_suffix(dp.name, prefix="Dose_", ext=".nii.gz")
                matched_plan = plans_by_uid.get(str(fallback_uid)) if fallback_uid else plan_default
                matched_plan_name = (
                    plan_name_by_uid.get(str(fallback_uid)) if fallback_uid else None
                )
                if matched_plan is not None and fallback_uid is not None:
                    matched_plan_uids.add(str(fallback_uid))
            elif ref_plan_uid is not None:
                matched_plan_uids.add(str(ref_plan_uid))

            dose_key = _extract_dose_key(dp.name)
            label = f"Dose {dose_key}"
            if matched_plan is not None:
                label += " + plan"
            selections.append(
                DosePlanSelection(
                    key=f"dosefile:{dp.name}",
                    label=label,
                    dose=dose,
                    plan=matched_plan,
                    plan_name=matched_plan_name,
                )
            )

        # Keep plans without any linked dose visible as compare candidates.
        for uid, plan in plans_by_uid.items():
            if uid in matched_plan_uids:
                continue
            selections.append(
                DosePlanSelection(
                    key=f"planfile:{uid}",
                    label="Plan only",
                    dose=None,
                    plan=plan,
                    plan_name=plan_name_by_uid.get(uid),
                )
            )

        if not selections:
            return ViewerDataBundle(ct=ct, masks=masks, dose=None, plan=plan_default)

        primary = selections[0]
        return ViewerDataBundle(
            ct=ct, masks=masks, dose=primary.dose, plan=primary.plan, selections=selections
        )

    @staticmethod
    def structure_colors(mask_names: list[str]) -> dict[str, tuple[int, int, int]]:
        """Return a deterministic RGB color for each ROI name.

        Args:
            mask_names: List of structure names.

        Returns:
            Mapping from name to an ``(R, G, B)`` tuple in the range 0–255.
        """
        return {name: _color_for_name(name) for name in mask_names}
