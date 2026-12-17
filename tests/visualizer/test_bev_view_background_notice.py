"""Qt tests for the beam's-eye view: the status line says when the anatomy background (DRR,
structure contours) does not apply to the shown beam.

The background is drawn for couch 0 and head-first supine. Rendered offscreen.
"""

import numpy as np
import pytest

# Skip when Qt is absent or installed but not loadable (e.g. a system without libEGL).
pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
pytest.importorskip("pyqtgraph", exc_type=ImportError)

from PySide6 import QtWidgets  # noqa: E402

from pyconvert.visualizer.bev.bev_view import BEVView  # noqa: E402
from pyconvert.visualizer.config import ViewerConfig  # noqa: E402
from pyconvert.visualizer.models import PlanControlPoint, Volume3D  # noqa: E402

_DOES_NOT_APPLY = "ANATOMY BACKGROUND DOES NOT APPLY TO THIS BEAM"


@pytest.fixture(scope="module")
def qt_app():
    """One QApplication for the module (Qt allows a single instance per process)."""
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _view(qt_app) -> BEVView:
    rng = np.random.default_rng(0)
    ct = Volume3D(
        data=rng.integers(-1000, 1500, size=(32, 32, 24)).astype(np.float32),
        spacing_mm=np.array([5.0, 5.0, 5.0], dtype=np.float32),
        origin_mm=np.array([-80.0, -80.0, -60.0], dtype=np.float32),
        name="CT",
    )
    return BEVView(config=ViewerConfig(), ct=ct)


def _control_point() -> PlanControlPoint:
    return PlanControlPoint(
        gantry_angle_deg=30.0,
        cumulative_meterset_weight=0.5,
        leaf_positions_mm=np.tile(np.array([[-10.0, 10.0]], dtype=np.float32), (80, 1)),
        asymy_mm=np.array([-100.0, 100.0], dtype=np.float32),
        collimator_angle_deg=0.0,
    )


def _status(view: BEVView, **kwargs) -> str:
    view.render(cp=_control_point(), beam_meterset=100.0, beam_number=1, **kwargs)
    return view.status_label.text()


def test_no_notice_for_couch_zero_and_head_first_supine(qt_app):
    status = _status(_view(qt_app), patient_support_angle_deg=0.0, patient_position="HFS")

    assert _DOES_NOT_APPLY not in status
    assert "not stated" not in status


@pytest.mark.parametrize(
    ("couch", "position", "reasons"),
    [
        (15.0, "HFS", "couch 15.0°"),
        (0.0, "HFP", "patient position HFP"),
        (270.0, "FFS", "couch 270.0°, patient position FFS"),
    ],
)
def test_status_line_says_when_the_background_does_not_apply(qt_app, couch, position, reasons):
    status = _status(_view(qt_app), patient_support_angle_deg=couch, patient_position=position)

    assert f"{_DOES_NOT_APPLY} ({reasons}; it is drawn for couch 0°, HFS)" in status
    assert "Gantry 30.0°" in status  # the rest of the status line is still there


def test_status_line_names_values_the_plan_data_does_not_state(qt_app):
    status = _status(_view(qt_app))  # neither value handed over

    assert "couch angle not stated" in status
    assert "patient position not stated" in status
    assert _DOES_NOT_APPLY not in status


def test_leaves_jaws_and_background_are_still_drawn_under_the_notice(qt_app):
    """The notice replaces nothing: same picture as for a beam the background is valid for."""
    view = _view(qt_app)
    _status(view, patient_support_angle_deg=0.0, patient_position="HFS")
    image = view.image_item.image.copy()
    leaves, jaws = len(view._leaf_items), len(view._jaw_items)

    _status(view, patient_support_angle_deg=30.0, patient_position="HFP")

    assert np.array_equal(view.image_item.image, image)
    assert (len(view._leaf_items), len(view._jaw_items)) == (leaves, jaws)
    assert leaves > 0 and jaws > 0


def test_notice_is_shown_in_compare_mode_too(qt_app):
    status = _status(
        _view(qt_app),
        compare_cp=_control_point(),
        compare_beam_meterset=90.0,
        patient_support_angle_deg=10.0,
        patient_position="HFS",
    )

    assert f"{_DOES_NOT_APPLY} (couch 10.0°;" in status
