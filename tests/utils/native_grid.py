"""Test helper: put a loaded case on its native grids with interpolation off.

The same state the released dataset is written in (``example_scripts/export_dataset.py``): image,
dose and structure handlers keep their source voxel grid (``propagate_original``), plans keep
their native control points (``interpolate=False``).
"""

from __future__ import annotations

from pathlib import Path

from pyconvert.case import Case
from pyconvert.constants import Modality


def put_on_native_grids(case: Case, config_path: Path | None = None) -> None:
    """Preprocess ``case`` in place onto its native grids, without interpolation.

    Args:
        case: A case loaded with :meth:`Case.from_dicom`.
        config_path: Preprocessing config forwarded to the plan handler (control-point handling
            only; ``None`` is fine with ``interpolate=False``).
    """
    for modality in (*Modality.image_modalities(), Modality.RTDOSE, Modality.RTSTRUCT):
        for handler in case.get_handlers(modality):
            handler.propagate_original()
    for handler in case.get_handlers(Modality.RTPLAN):
        handler.preprocess(config_path=config_path, interpolate=False)
