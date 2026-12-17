"""Interpolation specification for VMAT control-point sampling.

This module defines :class:`InterpolationSpec`, a validated container for the
parameters that drive :meth:`pyconvert.handlers.plan.beam.Beam.interpolate`. The spec
builds the target gantry-angle grid over a beam's arc window in the native
(RayStation / IEC / DICOM) convention, the same as the non-interpolated path and
the source DICOM, so interpolated angles carry no offset.

The spec exposes three mutually-exclusive sampling modes:

- ``num_points``: a fixed count of equidistant control points across the window
  (uniform count across arcs; tensor-friendly).
- ``spacing_deg``: an equidistant angular step (uniform density; per-arc counts
  vary). The grid is anchored at the window start and steps the exact requested
  spacing; when the window is not evenly divisible by the spacing, the final
  interval is shortened to land on ``stop`` and a warning is logged.
- ``angles``: an explicit list of native target angles (permits non-equidistant
  sampling; also "keep original" by passing the source angles).

Window (``num_points`` / ``spacing_deg`` only): by default each beam is sampled
over its own true arc extent (first -> last gantry angle), which produces no
padding. Optionally, ``start_angle`` / ``stop_angle`` pin a fixed absolute window
applied to every beam ("map every plan onto a full arc"); grid points inside the
real arc are interpolated active, and grid points in the pinned window but
outside the real arc become inactive boundary-copied padding
(:meth:`pyconvert.handlers.plan.beam.Beam.interpolate`). The optional
``neutralize_inactive_cps`` flag additionally blanks those inactive padding CPs'
``MLCX`` / ``ASYMY`` to a closed-leaf sentinel (an ML-representation option; the
default boundary copy is safe for writing back to DICOM).

Classes:
  - InterpolationSpec: Validated sampling specification + grid builder.

Typical usage example::

    spec = InterpolationSpec(num_points=180)
    grid = spec.build_grid(start=210.0, stop=510.0)  # unwrapped native frame

    spec = InterpolationSpec(spacing_deg=2.0)                       # uniform density
    spec = InterpolationSpec(angles=[210.0, 250.0, 300.0])         # explicit grid
    spec = InterpolationSpec(num_points=360, start_angle=0.0, stop_angle=0.0)  # full arc
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = ["InterpolationSpec"]

logger = logging.getLogger(__name__)

# Relative tolerance (in units of "number of steps") for deciding whether a window
# is evenly divisible by the spacing, robust to floating-point drift.
_DIVISIBILITY_TOL = 1e-9


@dataclass
class InterpolationSpec:
    """Validated specification for interpolating a VMAT beam's control points.

    The sample grid is built over an *unwrapped* native gantry-angle window
    supplied by the caller (see :meth:`build_grid`), so the spec itself is
    convention-agnostic: it never applies a gantry-angle shift.

    Exactly one of ``num_points``, ``spacing_deg`` or ``angles`` must be set (they
    are mutually exclusive sampling modes).

    Attributes:
        num_points (int | None): Number of equidistant control points to sample
            across the window. Must be a positive integer when set.
        spacing_deg (float | None): Equidistant angular step, in degrees. Must be a
            positive number when set. The grid anchors at the window start and
            shortens its final interval to land on the window stop.
        angles (Sequence[float] | None): Explicit list of native target angles,
            each in ``[0, 360)``. Must be non-empty when set. Permits
            non-equidistant sampling (and "keep original" via the source angles).
        start_angle (float | None): Optional pinned-window start, in ``[0, 360]``.
            Only valid with ``num_points`` / ``spacing_deg``. Must be set together
            with ``stop_angle``; ``None`` means "use each beam's true arc extent".
        stop_angle (float | None): Optional pinned-window stop, in ``[0, 360]``.
            Set together with ``start_angle``. When ``start_angle == stop_angle``,
            the window is a full 360-degree arc.
        neutralize_inactive_cps (bool): When ``True``, inactive padding control
            points keep their boundary-flat cumulative meterset weight (zero
            incremental MU) but have ``MLCX`` / ``ASYMY`` blanked to a closed-leaf
            sentinel, so they cannot be misread as a delivered aperture. Default
            ``False`` (boundary copy), which is safe for writing back to DICOM;
            neutralizing is an ML-representation option. Only affects inactive
            padding CPs.
    """

    num_points: int | None = None
    spacing_deg: float | None = None
    angles: Sequence[float] | None = None
    start_angle: float | None = None
    stop_angle: float | None = None
    neutralize_inactive_cps: bool = False

    def __post_init__(self) -> None:
        """Validate the sampling mode and the optional pinned window.

        Raises:
            ValueError: If not exactly one sampling mode is set; if ``num_points``
                is not a positive integer; if ``spacing_deg`` is not a positive
                number; if ``angles`` is empty or contains an angle outside
                ``[0, 360)``; if only one of ``start_angle`` / ``stop_angle`` is
                set, or either is outside ``[0, 360]``; or if a pinned window is
                combined with the ``angles`` mode. ``bool`` is rejected for the
                numeric modes, since ``bool`` is a subclass of ``int``.
        """
        modes_set = sum(x is not None for x in (self.num_points, self.spacing_deg, self.angles))
        if modes_set != 1:
            raise ValueError(
                "InterpolationSpec requires exactly one of num_points, spacing_deg or angles "
                f"to be set (got num_points={self.num_points!r}, spacing_deg={self.spacing_deg!r}, "
                f"angles={self.angles!r})."
            )

        if self.num_points is not None:
            if (
                isinstance(self.num_points, bool)
                or not isinstance(self.num_points, (int, np.integer))
                or self.num_points <= 0
            ):
                raise ValueError(
                    "InterpolationSpec.num_points must be a positive integer, "
                    f"got {self.num_points!r}."
                )
        elif self.spacing_deg is not None:
            if (
                isinstance(self.spacing_deg, bool)
                or not isinstance(self.spacing_deg, (int, float, np.integer, np.floating))
                or self.spacing_deg <= 0
            ):
                raise ValueError(
                    "InterpolationSpec.spacing_deg must be a positive number, "
                    f"got {self.spacing_deg!r}."
                )
        else:
            self._validate_angles()

        self._validate_pinned_window()

    def _validate_angles(self) -> None:
        """Validate the explicit ``angles`` sampling mode.

        Raises:
            ValueError: If ``angles`` is empty or any angle is outside ``[0, 360)``.
        """
        assert self.angles is not None  # guaranteed by the caller
        vals = list(self.angles)
        if not vals:
            raise ValueError("InterpolationSpec.angles must be a non-empty sequence.")
        for a in vals:
            if not (0.0 <= float(a) < 360.0):
                raise ValueError(
                    f"InterpolationSpec.angles must all be within [0, 360), got {a!r}."
                )

    def _validate_pinned_window(self) -> None:
        """Validate the optional ``start_angle`` / ``stop_angle`` pinned window.

        Raises:
            ValueError: If only one of ``start_angle`` / ``stop_angle`` is set,
                either is outside ``[0, 360]``, or a pinned window is combined with
                the ``angles`` mode.
        """
        start_set = self.start_angle is not None
        stop_set = self.stop_angle is not None
        if start_set != stop_set:
            raise ValueError(
                "InterpolationSpec.start_angle and stop_angle must be set together "
                f"(got start_angle={self.start_angle!r}, stop_angle={self.stop_angle!r})."
            )
        if not start_set:
            return

        if self.angles is not None:
            raise ValueError(
                "InterpolationSpec start_angle/stop_angle apply to num_points or spacing_deg, "
                "not to the explicit angles mode."
            )
        for name, value in (("start_angle", self.start_angle), ("stop_angle", self.stop_angle)):
            if not (0.0 <= float(value) <= 360.0):  # type: ignore[arg-type]  # both non-None here
                raise ValueError(
                    f"InterpolationSpec.{name} must be within [0, 360], got {value!r}."
                )

    @property
    def has_pinned_window(self) -> bool:
        """bool: Whether an absolute ``start_angle`` / ``stop_angle`` window is set."""
        return self.start_angle is not None

    def build_grid(self, start: float, stop: float) -> np.ndarray:
        """Build the target sample angles over an (unwrapped) window.

        Only valid for the ``num_points`` / ``spacing_deg`` modes; the explicit
        ``angles`` mode carries its own grid.

        Args:
            start (float): First angle of the window, in the caller's unwrapped
                native frame.
            stop (float): Last angle of the window, in the same unwrapped frame.

        Returns:
            np.ndarray: The target angles from ``start`` to ``stop`` inclusive, in
            the same unwrapped frame. The direction follows ``start`` -> ``stop``
            (decreasing for a counter-clockwise arc), so the caller can map each
            value back to ``[0, 360)`` for output.

        Raises:
            ValueError: If called on an ``angles``-mode spec.
        """
        if self.angles is not None:
            raise ValueError("build_grid is not applicable to the explicit angles mode.")
        start = float(start)
        stop = float(stop)
        if self.num_points is not None:
            return np.linspace(start, stop, self.num_points)
        # spacing_deg mode (validated non-None and positive in __post_init__).
        return self._build_spacing_grid(start, stop)

    def _build_spacing_grid(self, start: float, stop: float) -> np.ndarray:
        """Build an anchored equidistant grid by fixed angular step.

        Anchors at ``start`` and takes exact ``spacing_deg`` steps toward ``stop``;
        if the window is not evenly divisible by the spacing, the final interval is
        shortened so the grid still lands on ``stop`` and a warning is logged.

        Args:
            start (float): Window start (unwrapped native frame).
            stop (float): Window stop (unwrapped native frame).

        Returns:
            np.ndarray: Anchored equidistant angles from ``start`` to ``stop``
            inclusive; the final interval may be shorter than ``spacing_deg``.
        """
        assert self.spacing_deg is not None  # guaranteed by __post_init__
        spacing = float(self.spacing_deg)
        span = stop - start
        if span == 0.0:
            # Degenerate (single-angle) window: nothing to step across.
            return np.array([start], dtype=float)

        step = spacing * np.sign(span)
        ratio = abs(span) / spacing
        n_round = round(ratio)
        divisible = abs(n_round - ratio) <= _DIVISIBILITY_TOL
        n_full = n_round if divisible else int(np.floor(ratio))

        points = [start + i * step for i in range(n_full + 1)]
        if divisible:
            # Land exactly on stop, avoiding floating-point drift on the last step.
            points[-1] = stop
        else:
            # Non-divisible window: shorten the final interval to land on stop.
            points.append(stop)
            logger.warning(
                "Interpolation window [%s, %s] (span %.6g deg) is not evenly divisible by "
                "spacing_deg=%s; shortening the final interval to land on the stop angle.",
                start,
                stop,
                span,
                spacing,
            )
        return np.array(points, dtype=float)
