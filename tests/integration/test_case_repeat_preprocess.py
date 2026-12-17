"""Contract test: Case.preprocess_all can be called repeatedly on one loaded Case."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

from pyconvert.case import Case
from pyconvert.constants import Modality

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CASE_DIR = PROJECT_ROOT / "tests" / "example_data" / "dicom" / "MrAlderson" / "Case1"
CONFIG_SMALL = PROJECT_ROOT / "src" / "pyconvert" / "configs" / "config_small.json"
CONFIG_LARGE = PROJECT_ROOT / "src" / "pyconvert" / "configs" / "config_large.json"
MODALITIES = ["CT", "RTSTRUCT", "RTDOSE", "RTPLAN"]


def _assert_cases_bit_identical(actual: Case, expected: Case) -> None:
    np.testing.assert_array_equal(
        actual.get_handler(Modality.CT).grid_data.data,
        expected.get_handler(Modality.CT).grid_data.data,
    )

    actual_dose = actual.get_handler(Modality.RTDOSE).grid_data_dict
    expected_dose = expected.get_handler(Modality.RTDOSE).grid_data_dict
    assert set(actual_dose.keys()) == set(expected_dose.keys())
    for key in expected_dose:
        np.testing.assert_array_equal(
            actual_dose[key].data,
            expected_dose[key].data,
            err_msg=f"Dose mismatch for {key}",
        )

    actual_ss = actual.get_handler(Modality.RTSTRUCT)
    expected_ss = expected.get_handler(Modality.RTSTRUCT)
    assert set(actual_ss.structures.keys()) == set(expected_ss.structures.keys())
    for roi_name in expected_ss.structures:
        np.testing.assert_array_equal(
            actual_ss.structures[roi_name].grid_data.data,
            expected_ss.structures[roi_name].grid_data.data,
            err_msg=f"ROI mismatch for {roi_name}",
        )

    assert (
        actual.get_handler(Modality.RTPLAN).processed_plan_info
        == expected.get_handler(Modality.RTPLAN).processed_plan_info
    )


def test_case_preprocess_all_repeatable_across_configs(caplog: pytest.LogCaptureFixture) -> None:
    """Calling preprocess_all twice on one Case matches fresh Case.from_dicom + preprocess_all."""
    fresh_small = Case.from_dicom(CASE_DIR, modalities=MODALITIES)
    fresh_small.preprocess_all(config_path=CONFIG_SMALL, isocenter="plan")

    fresh_large = Case.from_dicom(CASE_DIR, modalities=MODALITIES)
    fresh_large.preprocess_all(config_path=CONFIG_LARGE, isocenter="plan")

    reused = Case.from_dicom(CASE_DIR, modalities=MODALITIES)
    reused.preprocess_all(config_path=CONFIG_SMALL, isocenter="plan")
    _assert_cases_bit_identical(reused, fresh_small)

    with caplog.at_level(logging.WARNING):
        reused.preprocess_all(config_path=CONFIG_LARGE, isocenter="plan")
    assert "Plan data has already been processed" not in caplog.text
    _assert_cases_bit_identical(reused, fresh_large)

    reused.preprocess_all(config_path=CONFIG_SMALL, isocenter="plan")
    _assert_cases_bit_identical(reused, fresh_small)
