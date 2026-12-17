"""Qt tests for the beam's-eye view: leaves and jaws turn with the collimator angle.

Rendered offscreen on a 400 x 400 canvas (80 leaves of 5 mm), beam axis at (200, 200). Each
test compares the polygons the view drew with the rectangles of the unrotated collimator.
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

_PRIMARY_GREEN = (30, 170, 30)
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


def _control_point(collimator: float | None) -> PlanControlPoint:
    """Leaves open -10..10 mm, Y jaws -100..100 mm, X jaws -50..80 mm."""
    return PlanControlPoint(
        gantry_angle_deg=30.0,
        cumulative_meterset_weight=0.5,
        leaf_positions_mm=np.tile(np.array([[-10.0, 10.0]], dtype=np.float32), (80, 1)),
        asymy_mm=np.array([-100.0, 100.0], dtype=np.float32),
        collimator_angle_deg=collimator,
        asymx_mm=np.array([-50.0, 80.0], dtype=np.float32),
    )


def _polygons(items, rgb: tuple[int, int, int] | None = None) -> list[np.ndarray]:
    """Corner arrays ``(4, 2)`` of the drawn polygons (optionally of one colour), sorted."""
    found = []
    for item in items:
        if rgb is None or item.brush().color().getRgb()[:3] == rgb:
            polygon = item.polygon()
            found.append(np.array([[point.x(), point.y()] for point in polygon]))
    return sorted(found, key=lambda corners: corners.round(6).tolist())


def _turned(corners: np.ndarray, degrees: float) -> np.ndarray:
    """Corners turned counter-clockwise about the beam axis (200, 200)."""
    angle = np.deg2rad(degrees)
    offsets = corners - 200.0
    return 200.0 + np.stack(
        [
            offsets[:, 0] * np.cos(angle) - offsets[:, 1] * np.sin(angle),
            offsets[:, 0] * np.sin(angle) + offsets[:, 1] * np.cos(angle),
        ],
        axis=1,
    )


def _render(view: BEVView, cp: PlanControlPoint, **kwargs) -> None:
    view.render(cp=cp, beam_meterset=100.0, beam_number=1, **kwargs)


def _drawn(view: BEVView) -> tuple[list[np.ndarray], list[np.ndarray]]:
    return _polygons(view._leaf_items), _polygons(view._jaw_items)


@pytest.mark.parametrize("collimator", [0.0, None, 360.0])
def test_collimator_at_zero_or_not_stated_draws_the_plain_rectangles(qt_app, collimator):
    view = _view(qt_app)

    _render(view, _control_point(collimator))

    leaves, jaws = _drawn(view)
    assert len(leaves) == 80 and len(jaws) == 4  # 40 leaves between the Y jaws, two sides each
    for corners in [*leaves, *jaws]:  # axis-aligned: only two x and two y values
        assert len(set(corners[:, 0])) == 2 and len(set(corners[:, 1])) == 2
    assert sorted({(c[:, 0].min(), c[:, 0].max()) for c in leaves}) == [
        (150.0, 190.0),
        (210.0, 280.0),
    ]


@pytest.mark.parametrize("collimator", [30.0, 90.0, 213.5, 330.0])
def test_every_leaf_and_jaw_is_turned_about_the_beam_axis_by_the_collimator_angle(
    qt_app, collimator
):
    """Counter-clockwise on the canvas, i.e. as seen from the source."""
    view = _view(qt_app)
    _render(view, _control_point(0.0))
    plain_leaves, plain_jaws = _drawn(view)

    _render(view, _control_point(collimator))

    leaves, jaws = _drawn(view)
    for drawn, plain in ((leaves, plain_leaves), (jaws, plain_jaws)):
        expected = sorted(
            (_turned(corners, collimator) for corners in plain),
            key=lambda corners: corners.round(6).tolist(),
        )
        assert len(drawn) == len(expected)
        assert np.allclose(np.array(drawn), np.array(expected), atol=1e-6)


def test_lower_y_jaw_at_thirty_degrees_against_hand_computed_corners(qt_app):
    """The jaw below the opening covers (0, 0)-(400, 100); its corner (0, 0) is 200 mm left of
    and 200 mm below the axis, and lands at (126.79, -73.21)."""
    view = _view(qt_app)

    _render(view, _control_point(30.0))

    corners = np.concatenate(_polygons(view._jaw_items))
    target = np.array(
        [200.0 - 200.0 * np.cos(np.pi / 6) + 100.0, 200.0 - 100.0 - 200.0 * np.cos(np.pi / 6)]
    )
    assert np.allclose(target, [126.794919, -73.205081])
    assert np.isclose(np.abs(corners - target).sum(axis=1).min(), 0.0, atol=1e-6)


def test_drr_background_does_not_turn_with_the_collimator(qt_app):
    """The anatomy is drawn in the gantry frame, which the collimator does not move."""
    view = _view(qt_app)

    _render(view, _control_point(0.0))
    plain = view.image_item.image.copy()
    _render(view, _control_point(60.0))

    assert np.array_equal(view.image_item.image, plain)


def test_view_grows_to_show_a_leaf_bank_turned_beyond_the_canvas_corners(qt_app):
    view = _view(qt_app)
    view.resize(600, 600)
    view.show()

    _render(view, _control_point(45.0))
    qt_app.processEvents()

    corners = np.concatenate([*_polygons(view._leaf_items), *_polygons(view._jaw_items)])
    assert corners[:, 0].min() < 0.0 and corners[:, 0].max() > 400.0  # beyond the canvas
    (x_low, x_high), (y_low, y_high) = view.plot.viewRange()
    assert x_low <= corners[:, 0].min() and x_high >= corners[:, 0].max()
    assert y_low <= corners[:, 1].min() and y_high >= corners[:, 1].max()


def test_compared_plan_is_turned_by_its_own_collimator_angle(qt_app):
    view = _view(qt_app)
    _render(view, _control_point(0.0))
    plain_leaves, _ = _drawn(view)

    _render(view, _control_point(30.0), compare_cp=_control_point(30.0))

    expected = sorted(
        (_turned(corners, 30.0) for corners in plain_leaves),
        key=lambda corners: corners.round(6).tolist(),
    )
    for rgb in (_PRIMARY_GREEN, _COMPARE_ORANGE):
        drawn = _polygons(view._leaf_items, rgb)
        assert np.allclose(np.array(drawn), np.array(expected), atol=1e-6)


@pytest.mark.parametrize(
    ("collimator", "text"),
    [(30.0, "Coll 30.0°"), (0.0, "Coll 0.0°"), (None, "Coll not stated (drawn at 0°)")],
)
def test_status_line_states_the_collimator_angle_or_that_it_is_missing(qt_app, collimator, text):
    view = _view(qt_app)

    _render(view, _control_point(collimator))
    assert text in view.status_label.text()

    _render(
        view,
        _control_point(collimator),
        compare_cp=_control_point(collimator),
        compare_beam_meterset=90.0,
    )
    assert text in view.status_label.text()
