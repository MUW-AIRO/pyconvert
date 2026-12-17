"""Tests for the viewer's DVH helper and ROI display names.

Tests:
- ``cumulative_dvh`` equals counting ``dose >= d`` directly, including ties and empty input.
- ``display_roi_name`` strips only a trailing UID suffix, keeping names with underscores apart.
"""

import numpy as np
import pytest

pytest.importorskip("skimage", exc_type=ImportError)  # viewer extra

from pyconvert.visualizer.geometry import cumulative_dvh, display_roi_name  # noqa: E402


def test_cumulative_dvh_matches_direct_count():
    """Sorted-lookup DVH equals 100 * #(dose >= d) / n for every bin."""
    rng = np.random.default_rng(0)
    doses = np.round(rng.uniform(0, 60, 5000), 1)  # rounding creates ties at bin edges
    bins = np.linspace(0, 61, 256)
    expected = np.array([100.0 * (doses >= d).sum() / doses.size for d in bins])
    np.testing.assert_allclose(cumulative_dvh(np.sort(doses), bins), expected)
    assert not cumulative_dvh(np.array([]), bins).any()


def test_display_roi_name_keeps_underscored_names():
    """Femoral heads stay distinct; pipeline UID suffixes are removed."""
    assert display_roi_name("Femur_Head_L") == "Femur_Head_L"
    assert display_roi_name("Femur_Head_R_1.2.752.243.1.1.2021") == "Femur_Head_R"
    assert display_roi_name("Bladder_1.2.752.243") == "Bladder"
    assert display_roi_name("zRectum~_W") == "zRectum~_W"
