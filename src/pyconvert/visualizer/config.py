from dataclasses import dataclass


@dataclass(frozen=True)
class ViewerConfig:
    """Immutable display defaults and layout constants for the RT visualizer."""

    dose_alpha_default: float = 0.45
    dose_alpha_min: float = 0.0
    dose_alpha_max: float = 1.0
    bev_width_px: int = 400  # 400 mm field width
    bev_leaf_height_px: int = 5  # 5mm per leaf (80 leaves * 5 = 400 px, quadratic)
    playback_interval_ms: int = 130
