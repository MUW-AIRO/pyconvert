from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Volume3D:
    """Immutable 3-D voxel array with physical spacing and world-space origin."""

    data: np.ndarray
    spacing_mm: np.ndarray
    origin_mm: np.ndarray
    name: str = "volume"


@dataclass(frozen=True)
class DoseVolume:
    """Dose distribution wrapped in a ``Volume3D`` together with its physical unit."""

    volume: Volume3D
    unit: str = "Gy"


@dataclass(frozen=True)
class PlanControlPoint:
    """Single control point in an RT plan beam, including gantry angle and MLC positions."""

    gantry_angle_deg: float
    cumulative_meterset_weight: float
    leaf_positions_mm: np.ndarray
    # Y jaw pair [y1, y2] in mm, whichever way the plan stores it (ASYMY or Y); an empty array
    # for a beam without Y jaws.
    asymy_mm: np.ndarray
    collimator_angle_deg: float | None = None
    is_active: bool = True
    # X jaw pair [x1, x2] in mm (ASYMX or X); None for a beam without X jaws.
    asymx_mm: np.ndarray | None = None


@dataclass(frozen=True)
class PlanBeam:
    """One treatment beam with its meterset, energy, and ordered control points."""

    beam_number: int
    beam_meterset: float
    gantry_rotation_direction: str
    nominal_energy: str
    control_points: list[PlanControlPoint]
    isocenter_mm: list[float] | None = None  # [X, Y, Z] in patient mm; None if unavailable
    # MLCX leaf position boundaries in mm (leaf pairs + 1 values); None if the plan data holds
    # none (the leaves are then drawn with equal heights).
    leaf_boundaries_mm: np.ndarray | None = None
    # Couch angle (PatientSupportAngle) in degrees and patient position (e.g. "HFS") as the
    # plan data states them; None when it states none. The beam's-eye-view background is drawn
    # for couch 0 and head-first supine only, and the view says so for any other beam.
    patient_support_angle_deg: float | None = None
    patient_position: str | None = None


@dataclass(frozen=True)
class PlanTimeline:
    """Ordered collection of treatment beams representing a complete RT plan."""

    beams: list[PlanBeam]


@dataclass(frozen=True)
class DosePlanSelection:
    """A labelled pairing of an optional dose volume and an optional plan, used in the UI selector."""  # noqa: E501

    key: str
    label: str
    dose: DoseVolume | None = None
    plan: PlanTimeline | None = None
    plan_name: str | None = None


@dataclass
class ViewerDataBundle:
    """All data required by the visualizer: CT, masks, optional dose and plan, and plan/dose selections."""  # noqa: E501

    ct: Volume3D
    masks: dict[str, Volume3D] = field(default_factory=dict)
    dose: DoseVolume | None = None
    plan: PlanTimeline | None = None
    selections: list[DosePlanSelection] = field(default_factory=list)


@dataclass
class ViewerState:
    """Mutable UI state: current slice indices, dose display settings, and visible structures."""

    x_idx: int
    y_idx: int
    z_idx: int
    dose_visible: bool = True
    dose_alpha: float = 0.45
    dose_threshold: float = 0.0
    visible_masks: set[str] = field(default_factory=set)
    beam_idx: int = 0
    cp_idx: int = 0

    @classmethod
    def from_volume(cls, volume: Volume3D, visible_masks: set[str] | None = None) -> ViewerState:
        """Create a ``ViewerState`` centred on ``volume`` with all slices at mid-point.

        Args:
            volume: Reference volume used to determine initial slice indices.
            visible_masks: Initial set of visible ROI names; defaults to empty.

        Returns:
            A new ``ViewerState`` with ``x/y/z_idx`` set to the centre of ``volume``.
        """
        x, y, z = volume.data.shape
        return cls(
            x_idx=x // 2,
            y_idx=y // 2,
            z_idx=z // 2,
            visible_masks=visible_masks or set(),
        )
