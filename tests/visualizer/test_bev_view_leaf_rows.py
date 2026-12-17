"""Qt tests for the beam's-eye view: leaf rows follow the leaf position boundaries.

The view is rendered offscreen. Each test builds a small CT and one or two beams whose leaf
banks differ in leaf width, and checks what the view actually put on its canvas:

- the canvas height is the extent of the leaf bank, not the leaf count times a fixed height;
- every drawn leaf lies between its two boundaries;
- the DRR warm-up prepares exactly the image size the view later asks for;
- an even 5 mm bank (the phantom's) is drawn the same with and without its boundaries;
- a compared plan with another leaf bank is drawn with its own rows, on the same beam axis.
"""

import numpy as np
import pytest

# Skip when Qt is absent or installed but not loadable (e.g. a system without libEGL).
pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
pytest.importorskip("pyqtgraph", exc_type=ImportError)

from PySide6 import QtWidgets  # noqa: E402

from pyconvert.visualizer.bev.bev_view import BEVView  # noqa: E402
from pyconvert.visualizer.config import ViewerConfig  # noqa: E402
from pyconvert.visualizer.models import (  # noqa: E402
    PlanBeam,
    PlanControlPoint,
    PlanTimeline,
    Volume3D,
)

_PRIMARY_GREEN = (30, 170, 30)
_COMPARE_ORANGE = (220, 140, 30)


@pytest.fixture(scope="module")
def qt_app():
    """One QApplication for the module (Qt allows a single instance per process)."""
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _boundaries(widths: list[float]) -> np.ndarray:
    """Boundaries of a leaf bank with the given leaf widths (mm), centred on the beam axis."""
    return (np.concatenate([[0.0], np.cumsum(widths)]) - sum(widths) / 2).astype(np.float32)


_EVEN_80 = _boundaries([5.0] * 80)  # 400 mm, the phantom's bank
_WIDE_OUTER_60 = _boundaries([10.0] * 10 + [5.0] * 40 + [10.0] * 10)  # 400 mm
_NARROW_60 = _boundaries([5.0] * 14 + [2.5] * 32 + [5.0] * 14)  # 220 mm


def _view(qt_app) -> BEVView:
    rng = np.random.default_rng(0)
    ct = Volume3D(
        data=rng.integers(-1000, 1500, size=(32, 32, 24)).astype(np.float32),
        spacing_mm=np.array([5.0, 5.0, 5.0], dtype=np.float32),
        origin_mm=np.array([-80.0, -80.0, -60.0], dtype=np.float32),
        name="CT",
    )
    return BEVView(config=ViewerConfig(), ct=ct)


def _control_point(num_leaf_pairs: int, gantry: float = 30.0) -> PlanControlPoint:
    """Every leaf open 20 mm wide; Y jaws open from -150 to 150 mm.

    The jaw edges lie on leaf boundaries of all three banks used here, so every leaf is either
    shown whole or hidden whole.
    """
    return PlanControlPoint(
        gantry_angle_deg=gantry,
        cumulative_meterset_weight=0.5,
        leaf_positions_mm=np.tile(np.array([[-10.0, 10.0]], dtype=np.float32), (num_leaf_pairs, 1)),
        asymy_mm=np.array([-150.0, 150.0], dtype=np.float32),
    )


def _rects(view: BEVView, rgb: tuple[int, int, int]) -> list[tuple[float, float]]:
    """``(top row, height)`` of every drawn leaf blocker of the given colour."""
    found = []
    for item in view._leaf_items:
        if item.brush().color().getRgb()[:3] == rgb:
            rect = item.polygon().boundingRect()  # at collimator 0 the polygon is the rectangle
            found.append((rect.y(), rect.height()))
    return found


def _render(view: BEVView, cp: PlanControlPoint, **kwargs) -> None:
    view.render(cp=cp, beam_meterset=100.0, beam_number=1, **kwargs)


def test_canvas_height_is_the_extent_of_the_leaf_bank(qt_app):
    """60 leaves over 400 mm: 400 rows with the boundaries, 300 with a fixed 5 rows per leaf."""
    view = _view(qt_app)
    cp = _control_point(60)

    _render(view, cp)
    assert view.image_item.image.shape[:2] == (300, 400)

    _render(view, cp, leaf_boundaries_mm=_WIDE_OUTER_60)
    assert view.image_item.image.shape[:2] == (400, 400)

    _render(view, cp, leaf_boundaries_mm=_NARROW_60)
    assert view.image_item.image.shape[:2] == (220, 400)


def test_every_leaf_is_drawn_between_its_two_boundaries(qt_app):
    view = _view(qt_app)

    _render(view, _control_point(60), leaf_boundaries_mm=_WIDE_OUTER_60)

    # A left and a right blocker share each row band. The jaws hide the 5 outermost leaves
    # on either side (rows 0-50 and 350-400), so 50 of the 60 leaves are shown.
    tops_and_heights = sorted(set(_rects(view, _PRIMARY_GREEN)))
    assert len(tops_and_heights) == 50
    shown = slice(5, 55)
    assert [top for top, _ in tops_and_heights] == (200.0 + _WIDE_OUTER_60[:-1])[shown].tolist()
    assert [height for _, height in tops_and_heights] == np.diff(_WIDE_OUTER_60)[shown].tolist()
    assert tops_and_heights[0] == (50.0, 10.0)  # an outer 10 mm leaf, not 5 rows
    assert tops_and_heights[5] == (100.0, 5.0)  # the first 5 mm leaf starts 100 mm off axis


def test_even_5_mm_bank_is_drawn_the_same_with_and_without_its_boundaries(qt_app):
    view = _view(qt_app)
    cp = _control_point(80)

    _render(view, cp)
    plain_image = view.image_item.image.copy()
    plain_rects = sorted(_rects(view, _PRIMARY_GREEN))

    _render(view, cp, leaf_boundaries_mm=_EVEN_80)

    assert np.array_equal(view.image_item.image, plain_image)
    assert sorted(_rects(view, _PRIMARY_GREEN)) == plain_rects
    assert len(plain_rects) == 120  # 60 leaves between the jaws, a blocker on either side


def test_warm_up_prepares_the_image_size_the_view_then_asks_for(qt_app):
    """Otherwise every control point would be rendered twice, once at the wrong height."""
    view = _view(qt_app)
    beam = PlanBeam(
        beam_number=1,
        beam_meterset=100.0,
        gantry_rotation_direction="CW",
        nominal_energy="6MV",
        control_points=[_control_point(60, gantry=angle) for angle in (10.0, 20.0)],
        leaf_boundaries_mm=_NARROW_60,
    )

    view.precompute_for_plan(PlanTimeline(beams=[beam]), max_angles=None, async_mode=False)

    assert sorted(key[:3] for key in view._ct_drr_cache) == [(400, 220, 10.0), (400, 220, 20.0)]
    cached = len(view._ct_drr_cache)
    for cp in beam.control_points:
        _render(view, cp, leaf_boundaries_mm=beam.leaf_boundaries_mm)
    assert len(view._ct_drr_cache) == cached  # render found what the warm-up prepared


def test_compared_plan_with_another_leaf_bank_keeps_its_own_rows_on_the_same_axis(qt_app):
    """Primary 400 mm bank, compared 220 mm bank: its rows sit 90 mm below the canvas top."""
    view = _view(qt_app)

    _render(
        view,
        _control_point(60),
        compare_cp=_control_point(60),
        leaf_boundaries_mm=_WIDE_OUTER_60,
        compare_leaf_boundaries_mm=_NARROW_60,
    )

    assert view.image_item.image.shape[:2] == (400, 400)  # the primary plan's canvas
    primary = sorted(set(_rects(view, _PRIMARY_GREEN)))
    compared = sorted(set(_rects(view, _COMPARE_ORANGE)))
    assert primary[0] == (50.0, 10.0)
    assert primary[-1] == (340.0, 10.0)
    assert len(compared) == 60
    assert compared[0][0] == 90.0  # 200 - 110: the bank's upper edge
    assert compared[-1][0] + compared[-1][1] == 310.0  # 200 + 110: its lower edge
    assert sum(height for _, height in compared) == 220.0


def test_compared_plan_with_the_same_leaf_bank_is_not_shifted(qt_app):
    view = _view(qt_app)

    _render(
        view,
        _control_point(60),
        compare_cp=_control_point(60),
        leaf_boundaries_mm=_WIDE_OUTER_60,
        compare_leaf_boundaries_mm=_WIDE_OUTER_60,
    )

    assert sorted(set(_rects(view, _COMPARE_ORANGE))) == sorted(set(_rects(view, _PRIMARY_GREEN)))
