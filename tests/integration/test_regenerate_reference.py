"""Tests for the golden-regeneration tool ``scripts/regenerate_reference.py``.

* A run writes every committed golden file of every committed case, at the same
  ``<Patient>/<Case>`` path, and its plan JSON equals the committed golden plan JSON.
* A run for which the pipeline produced no output raises instead of reporting success.

The regeneration is redirected to a temporary reference root, so the committed goldens are
never touched. Binary NIfTI outputs are compared by name only: their bytes are reproducible
on one platform but can differ by a float32 rounding step between CPU architectures.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = REPO_ROOT / "scripts" / "regenerate_reference.py"
_GOLDEN_SMALL = REPO_ROOT / "tests" / "example_data" / "processed_small"

_spec = importlib.util.spec_from_file_location("regenerate_reference", _SCRIPT)
assert _spec is not None and _spec.loader is not None
regen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(regen)


def _committed_cases() -> list[str]:
    """Relative ``<Patient>/<Case>`` paths of the committed small-grid goldens."""
    return sorted(
        plan.parent.relative_to(_GOLDEN_SMALL).as_posix()
        for plan in _GOLDEN_SMALL.glob("*/*/plan.json")
    )


def test_regenerate_writes_every_committed_golden_of_every_case(tmp_path):
    written = regen.regenerate(regen.CONFIG_SMALL, tmp_path, "small")

    cases = [ref_dir.relative_to(tmp_path).as_posix() for ref_dir in written]
    assert cases == _committed_cases()
    assert len(cases) >= 2  # the committed tree holds Case1 and Case2

    for case in cases:
        produced = {path.name for path in (tmp_path / case).iterdir()}
        committed = {path.name for path in (_GOLDEN_SMALL / case).iterdir()}
        assert produced == committed

        produced_plan = json.loads((tmp_path / case / "plan.json").read_text(encoding="utf-8"))
        committed_plan = json.loads(
            (_GOLDEN_SMALL / case / "plan.json").read_text(encoding="utf-8")
        )
        assert produced_plan == committed_plan


def test_regenerate_raises_when_the_pipeline_produced_no_output(tmp_path, monkeypatch):
    # A run that "succeeds" without writing any file must not be reported as regenerated.
    monkeypatch.setattr(regen.Preprocessor, "process_case", lambda self, **_kwargs: True)

    with pytest.raises(RuntimeError, match="produced no output file"):
        regen.regenerate(regen.CONFIG_SMALL, tmp_path, "small")
    assert not any(tmp_path.rglob("*.nii.gz"))
