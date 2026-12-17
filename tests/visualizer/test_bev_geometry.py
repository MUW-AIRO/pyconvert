import numpy as np
import pytest

from pyconvert.visualizer.bev.bev_geometry import (
    COLLIMATOR_DISPLAY_SIGN,
    BEVRect,
    background_notes,
    collimator_display_rotation_deg,
    render_bev_aperture,
    rotated_rect_corners,
    union_jaw_opening,
)


def test_render_bev_aperture_generates_nonzero_image_and_boundaries():
    leaf = np.array([[-20.0, 20.0], [-15.0, 15.0], [-10.0, 10.0]], dtype=np.float32)
    asymy = np.array([-5.0, 5.0], dtype=np.float32)

    img, leaf_rects, jaw_rects = render_bev_aperture(leaf, asymy, width_px=200, leaf_height_px=4)

    assert img.shape == (12, 200)
    assert img.max() > 0
    assert len(leaf_rects) >= leaf.shape[0]  # blocker regions at left/right of each leaf row
    assert len(jaw_rects) >= 1  # top and/or bottom jaws


def _boundaries(widths: list[float]) -> np.ndarray:
    """Boundaries of a leaf bank with the given leaf widths (mm), centred on the beam axis."""
    return np.concatenate([[0.0], np.cumsum(widths)]) - sum(widths) / 2


def test_even_5_mm_bank_renders_the_same_with_and_without_its_boundaries():
    """The phantom's 80 x 5 mm bank: the boundaries must not move a single pixel."""
    rng = np.random.default_rng(0)
    left = -rng.uniform(1.0, 60.0, size=80)
    leaf = np.stack([left, left + rng.uniform(2.0, 90.0, size=80)], axis=1).astype(np.float32)
    asymy = np.array([-120.0, 95.0], dtype=np.float32)

    plain = render_bev_aperture(leaf, asymy)
    with_boundaries = render_bev_aperture(leaf, asymy, leaf_boundaries_mm=_boundaries([5.0] * 80))

    assert plain[0].shape == (400, 400)
    assert np.array_equal(plain[0], with_boundaries[0])
    assert plain[1] == with_boundaries[1]
    assert plain[2] == with_boundaries[2]


def test_bank_with_wider_outer_leaves_is_drawn_over_its_real_400_mm():
    """60 leaves, 10 mm outer and 5 mm inner; all open 20 mm wide; jaws at the transitions."""
    leaf = np.tile(np.array([[-10.0, 10.0]], dtype=np.float32), (60, 1))
    asymy = np.array([-100.0, 100.0], dtype=np.float32)  # exactly the 40 inner leaves
    boundaries = _boundaries([10.0] * 10 + [5.0] * 40 + [10.0] * 10)

    img, leaf_rects, jaw_rects = render_bev_aperture(leaf, asymy, leaf_boundaries_mm=boundaries)
    squeezed, _, _ = render_bev_aperture(leaf, asymy)

    assert img.shape == (400, 400)  # 400 mm of leaves; the equal-row layout gives 300 rows
    assert squeezed.shape == (300, 400)
    open_rows = np.flatnonzero(img.any(axis=1))
    assert open_rows.tolist() == list(range(100, 300))  # the jaws open 200 mm around row 200
    assert img[100:300, 190:210].all()
    # The jaws cover the outer leaves: rows 0-100 and 300-400.
    assert sorted((r.y1, r.y2) for r in jaw_rects) == [(0, 100), (300, 400)]
    # 40 inner leaves inside the jaws, a blocker left and right of each, 5 rows high.
    assert len(leaf_rects) == 80
    assert {r.y2 - r.y1 for r in leaf_rects} == {5}


def test_leaf_row_follows_its_boundaries_not_its_index():
    """Only leaf 0 (a 10 mm outer leaf) is open: it covers rows 0-10, not 0-5."""
    leaf = np.zeros((60, 2), dtype=np.float32)
    leaf[0] = [-30.0, 30.0]
    boundaries = _boundaries([10.0] * 10 + [5.0] * 40 + [10.0] * 10)

    img, _, _ = render_bev_aperture(
        leaf, np.array([-200.0, 200.0], dtype=np.float32), leaf_boundaries_mm=boundaries
    )

    assert np.flatnonzero(img.any(axis=1)).tolist() == list(range(0, 10))


def test_y_jaws_open_to_or_beyond_the_canvas_edge_hide_no_row():
    """Four 5 mm leaves (20 rows); the last row stays open too."""
    leaf = np.tile(np.array([[-10.0, 10.0]], dtype=np.float32), (4, 1))

    for jaws in ([-10.0, 10.0], [-1000.0, 1000.0]):
        img, leaf_rects, jaw_rects = render_bev_aperture(
            leaf, np.array(jaws, dtype=np.float32), width_px=100, leaf_height_px=5
        )

        assert np.flatnonzero(img.any(axis=1)).tolist() == list(range(20))
        assert jaw_rects == []
        assert sorted({(r.y1, r.y2) for r in leaf_rects}) == [(0, 5), (5, 10), (10, 15), (15, 20)]


# --- Jaws: Y jaws may be absent, X jaws limit the field along the leaf travel -----------------


def _open_leaves(count: int = 4, half_width: float = 30.0) -> np.ndarray:
    """``count`` leaves of 5 mm (20 rows for four), each open ``2 * half_width`` mm."""
    return np.tile(np.array([[-half_width, half_width]], dtype=np.float32), (count, 1))


@pytest.mark.parametrize("no_y_jaws", [None, np.zeros(0, dtype=np.float32)])
def test_beam_without_y_jaws_hides_no_row_and_draws_no_jaw(no_y_jaws):
    """No jaw rectangle is drawn and every row stays open."""
    img, leaf_rects, jaw_rects = render_bev_aperture(_open_leaves(), no_y_jaws, width_px=100)

    assert jaw_rects == []
    assert np.flatnonzero(img.any(axis=1)).tolist() == list(range(20))
    assert sorted({(r.y1, r.y2) for r in leaf_rects}) == [(0, 5), (5, 10), (10, 15), (15, 20)]


def test_x_jaws_limit_the_field_along_the_leaf_travel():
    """Leaves open -30..30 mm, X jaws at -10 and 20 mm: the field is 30 mm wide, not 60."""
    y_jaws = np.array([-5.0, 5.0], dtype=np.float32)  # rows 5-15 of 20
    x_jaws = np.array([-10.0, 20.0], dtype=np.float32)  # columns 40-70 of 100

    img, leaf_rects, jaw_rects = render_bev_aperture(
        _open_leaves(), y_jaws, width_px=100, asymx_mm=x_jaws
    )
    wide, _, wide_jaws = render_bev_aperture(_open_leaves(), y_jaws, width_px=100)

    assert np.flatnonzero(img.any(axis=0)).tolist() == list(range(40, 70))
    assert np.flatnonzero(wide.any(axis=0)).tolist() == list(range(20, 80))  # without X jaws
    assert np.flatnonzero(img.any(axis=1)).tolist() == list(range(5, 15))
    # Two Y jaws over the full width, two X jaws between them: no overlap.
    assert sorted(tuple(r)[:4] for r in jaw_rects) == [
        (0, 0, 100, 5),
        (0, 5, 40, 15),
        (0, 15, 100, 20),
        (70, 5, 100, 15),
    ]
    assert len(wide_jaws) == 2
    # The leaves are open beyond both X jaws, so no leaf blocker is left inside the opening.
    assert leaf_rects == []


def test_leaf_blockers_are_drawn_between_the_x_jaws_only():
    """Leaves open -5..5 mm inside X jaws at -20..20: blockers from each jaw to the leaf tip."""
    img, leaf_rects, _ = render_bev_aperture(
        _open_leaves(half_width=5.0),
        np.array([-10.0, 10.0], dtype=np.float32),
        width_px=100,
        asymx_mm=np.array([-20.0, 20.0], dtype=np.float32),
    )

    assert np.flatnonzero(img.any(axis=0)).tolist() == list(range(45, 55))
    assert sorted({(r.x1, r.x2) for r in leaf_rects}) == [(30, 45), (55, 70)]


@pytest.mark.parametrize("x_jaws", [[30.0, 30.0], [40.0, 10.0]])
def test_closed_or_crossed_x_jaws_do_not_break_the_drawing(x_jaws):
    img, leaf_rects, jaw_rects = render_bev_aperture(
        _open_leaves(),
        np.array([-10.0, 10.0], dtype=np.float32),
        width_px=100,
        asymx_mm=np.array(x_jaws, dtype=np.float32),
    )

    assert img.shape == (20, 100)
    assert all(r.x2 >= r.x1 and r.y2 >= r.y1 for r in [*leaf_rects, *jaw_rects])
    if x_jaws[0] == x_jaws[1]:
        assert not img.any()  # closed jaws: nothing is open


def test_union_jaw_opening_is_the_outermost_extent_of_both_plans():
    assert union_jaw_opening(np.array([-20.0, 10.0]), np.array([-5.0, 30.0])).tolist() == [
        -20.0,
        30.0,
    ]


@pytest.mark.parametrize(
    ("first", "second"),
    [(None, np.array([-5.0, 5.0])), (np.array([-5.0, 5.0]), np.zeros(0)), (None, None)],
)
def test_union_jaw_opening_is_unlimited_when_a_plan_has_no_such_jaws(first, second):
    assert union_jaw_opening(first, second).size == 0


# --- Collimator rotation: rectangles turn about the beam axis --------------------------------

_AXIS = (200.0, 200.0)  # the beam axis on a 400 x 400 canvas


def test_collimator_angle_is_drawn_counter_clockwise_as_seen_from_the_source():
    """The view is seen from the source (x right, y up); IEC counts the angle that way round.

    If a comparison with a planning system shows the view mirrored,
    COLLIMATOR_DISPLAY_SIGN is the one value to flip, and this test with it.
    """
    assert COLLIMATOR_DISPLAY_SIGN == 1.0
    assert collimator_display_rotation_deg(30.0) == 30.0
    assert collimator_display_rotation_deg(330.0) == 330.0


def test_collimator_angle_that_is_not_stated_is_drawn_unrotated():
    assert collimator_display_rotation_deg(None) == 0.0


@pytest.mark.parametrize("rotation", [0.0, 360.0, -360.0])
def test_unrotated_rectangle_keeps_its_own_corners(rotation):
    corners = rotated_rect_corners(BEVRect(210, 100, 400, 105), rotation, _AXIS)

    assert corners.tolist() == [[210.0, 100.0], [400.0, 100.0], [400.0, 105.0], [210.0, 105.0]]


def test_quarter_turn_moves_a_blocker_from_the_right_of_the_axis_to_above_it():
    """Counter-clockwise by 90 degrees: (dx, dy) from the axis becomes (-dy, dx)."""
    corners = rotated_rect_corners(BEVRect(300, 190, 400, 210), 90.0, _AXIS)

    assert np.allclose(corners, [[210.0, 300.0], [210.0, 400.0], [190.0, 400.0], [190.0, 300.0]])


def test_thirty_degrees_against_hand_computed_corners():
    """100 mm and 200 mm to the right of the axis, turned by 30 degrees."""
    corners = rotated_rect_corners(BEVRect(300, 200, 400, 200), 30.0, _AXIS)

    half_sqrt3 = np.sqrt(3.0) / 2.0
    assert np.allclose(corners[0], [200.0 + 100.0 * half_sqrt3, 200.0 + 50.0])
    assert np.allclose(corners[1], [200.0 + 200.0 * half_sqrt3, 200.0 + 100.0])


@pytest.mark.parametrize("rotation", [17.0, 45.0, 90.0, 213.0, 330.0])
def test_rotation_is_about_the_beam_axis_and_keeps_shape_and_size(rotation):
    """Not about the canvas corner or the rectangle's own centre."""
    centred = rotated_rect_corners(BEVRect(190, 180, 210, 220), rotation, _AXIS)
    off_axis = rotated_rect_corners(BEVRect(250, 100, 300, 130), rotation, _AXIS)

    assert np.allclose(centred.mean(axis=0), _AXIS)  # a rectangle on the axis stays on it
    # Every corner keeps its distance from the axis; side lengths are unchanged.
    original = np.array([[250, 100], [300, 100], [300, 130], [250, 130]], dtype=float)
    assert np.allclose(
        np.linalg.norm(off_axis - _AXIS, axis=1), np.linalg.norm(original - _AXIS, axis=1)
    )
    sides = np.linalg.norm(np.roll(off_axis, -1, axis=0) - off_axis, axis=1)
    assert np.allclose(sides, [50.0, 30.0, 50.0, 30.0])
    # A different centre gives a different result.
    assert not np.allclose(
        off_axis, rotated_rect_corners(BEVRect(250, 100, 300, 130), rotation, (0.0, 0.0))
    )


# --- Anatomy background: valid for couch 0 and head-first supine only ------------------------


@pytest.mark.parametrize(
    ("couch", "position"),
    [(0.0, "HFS"), (360.0, "HFS"), (0.04, "hfs"), (359.97, " HFS "), (-0.0, "HFS")],
)
def test_no_note_for_a_beam_the_background_is_drawn_for(couch, position):
    assert background_notes(couch, position) == []


@pytest.mark.parametrize(
    ("couch", "position", "reasons"),
    [
        (15.0, "HFS", "couch 15.0°"),
        (345.0, "HFS", "couch 345.0°"),
        (0.06, "HFS", "couch 0.1°"),
        (0.0, "HFP", "patient position HFP"),
        (0.0, "ffs", "patient position FFS"),
        (90.0, "FFP", "couch 90.0°, patient position FFP"),
    ],
)
def test_note_names_every_reason_the_background_does_not_apply(couch, position, reasons):
    notes = background_notes(couch, position)

    assert notes == [
        f"ANATOMY BACKGROUND DOES NOT APPLY TO THIS BEAM ({reasons}; it is drawn for couch 0°, HFS)"
    ]


def test_values_the_plan_data_does_not_state_are_named_without_calling_the_background_wrong():
    assert background_notes(None, None) == ["couch angle not stated", "patient position not stated"]
    assert background_notes(0.0, None) == ["patient position not stated"]
    assert background_notes(None, "HFS") == ["couch angle not stated"]
    assert background_notes(0.0, "") == ["patient position not stated"]


def test_a_known_reason_and_an_unstated_value_are_both_reported():
    notes = background_notes(None, "HFP")

    assert notes[0].startswith(
        "ANATOMY BACKGROUND DOES NOT APPLY TO THIS BEAM (patient position HFP;"
    )
    assert notes[1:] == ["couch angle not stated"]
