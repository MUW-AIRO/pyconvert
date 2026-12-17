"""Qt tests for the beam's-eye view: Y jaws under either key or absent, and X jaws drawn.

Rendered offscreen. Each test checks the jaw and leaf rectangles the view put on its canvas.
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

_COMPARE_ORANGE = (220, 140, 30)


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


def _control_point(y_jaws, x_jaws=None, half_width: float = 10.0) -> PlanControlPoint:
    """80 leaves of 5 mm (a 400 x 400 canvas), every leaf open ``2 * half_width`` mm."""
    return PlanControlPoint(
        gantry_angle_deg=30.0,
        cumulative_meterset_weight=0.5,
        leaf_positions_mm=np.tile(np.array([[-half_width, half_width]], dtype=np.float32), (80, 1)),
        asymy_mm=np.asarray(y_jaws, dtype=np.float32),
        asymx_mm=None if x_jaws is None else np.asarray(x_jaws, dtype=np.float32),
    )


def _jaw_boxes(view: BEVView, rgb: tuple[int, int, int] | None = None) -> list[tuple]:
    """``(x, y, width, height)`` of every drawn jaw rectangle (optionally of one colour)."""
    boxes = []
    for item in view._jaw_items:
        if rgb is None or item.brush().color().getRgb()[:3] == rgb:
            rect = item.polygon().boundingRect()  # at collimator 0 the polygon is the rectangle
            boxes.append((rect.x(), rect.y(), rect.width(), rect.height()))
    return sorted(boxes)


def _leaf_columns(view: BEVView) -> set[tuple[float, float]]:
    """``(left, right)`` of every drawn leaf blocker."""
    boxes = [item.polygon().boundingRect() for item in view._leaf_items]
    return {(box.x(), box.x() + box.width()) for box in boxes}


def _render(view: BEVView, cp: PlanControlPoint, **kwargs) -> None:
    view.render(cp=cp, beam_meterset=100.0, beam_number=1, **kwargs)


def test_x_jaws_are_drawn_left_and_right_of_the_opening(qt_app):
    """Y jaws -100..100, X jaws -50..80 on a 400 x 400 canvas (beam axis at 200, 200)."""
    view = _view(qt_app)

    _render(view, _control_point([-100.0, 100.0], [-50.0, 80.0]))

    assert _jaw_boxes(view) == [
        (0.0, 0.0, 400.0, 100.0),  # Y jaw below the opening
        (0.0, 100.0, 150.0, 200.0),  # X jaw left of it
        (0.0, 300.0, 400.0, 100.0),  # Y jaw above
        (280.0, 100.0, 120.0, 200.0),  # X jaw right
    ]
    # Leaf blockers reach from each X jaw to the leaf tips at -10 and 10 mm.
    assert _leaf_columns(view) == {(150.0, 190.0), (210.0, 280.0)}


def test_beam_without_x_jaws_gets_only_its_y_jaws(qt_app):
    view = _view(qt_app)

    _render(view, _control_point([-100.0, 100.0]))

    assert _jaw_boxes(view) == [(0.0, 0.0, 400.0, 100.0), (0.0, 300.0, 400.0, 100.0)]
    assert _leaf_columns(view) == {(0.0, 190.0), (210.0, 400.0)}


def test_beam_without_y_jaws_is_drawn_without_any_jaw(qt_app):
    """No jaw rectangle is drawn, and every leaf is shown."""
    view = _view(qt_app)

    _render(view, _control_point(np.zeros(0)))

    assert _jaw_boxes(view) == []
    assert len(view._leaf_items) == 160  # all 80 leaves shown, a blocker on either side


def test_compared_plans_may_differ_in_which_jaws_they_have(qt_app):
    """Primary with Y and X jaws, compared plan with neither: both are drawn, nothing fails."""
    view = _view(qt_app)

    _render(
        view,
        _control_point([-100.0, 100.0], [-50.0, 80.0]),
        compare_cp=_control_point(np.zeros(0), half_width=20.0),
    )

    assert _jaw_boxes(view, _COMPARE_ORANGE) == []  # the compared plan has no jaws
    assert len(_jaw_boxes(view)) == 4  # the primary plan's own four
    # Without a common jaw limit the leaves of both plans are drawn over the full canvas.
    assert len(view._leaf_items) == 320


def test_compared_plans_with_x_jaws_are_clipped_to_the_outermost_opening(qt_app):
    """X jaws -50..80 and -90..40: the leaf blockers of both end at -90 and 80 mm."""
    view = _view(qt_app)

    _render(
        view,
        _control_point([-100.0, 100.0], [-50.0, 80.0]),
        compare_cp=_control_point([-100.0, 100.0], [-90.0, 40.0]),
    )

    assert _leaf_columns(view) == {(110.0, 190.0), (210.0, 280.0)}
    assert _jaw_boxes(view, _COMPARE_ORANGE) == [
        (0.0, 0.0, 400.0, 100.0),
        (0.0, 100.0, 110.0, 200.0),
        (0.0, 300.0, 400.0, 100.0),
        (240.0, 100.0, 160.0, 200.0),
    ]
