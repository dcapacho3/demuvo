"""Tests for the Theta* planner."""

import math

import numpy as np
import pytest
from robomath import Transform2D

from demuvo import AStar, Costmap
from demuvo.costmap import INSCRIBED, LETHAL
from demuvo.planners import ThetaStar
from demuvo.planners.theta_star import _line_price


def pose(x, y, yaw=0.0):
    """A pose from (x, y, angle)."""
    return Transform2D.from_xyt((x, y, yaw))


def grid(rows=30, cols=50):
    """An empty costmap of 0.1 m cells."""
    return np.zeros((rows, cols), np.uint8)


def walled():
    """A grid with a wall that has a gap at one end."""
    data = grid()
    data[:25, 25] = LETHAL
    return data


def made(planner_class, data, start, goal, **options):
    """The planner and its path over the grid between two (x, y) points."""
    planner = planner_class(**options)
    planner.configure(Costmap(data, 0.1))
    return planner, planner.plan(pose(*start), pose(*goal, 0.5))


def length(path):
    """The length of a path in metres."""
    return np.hypot(*np.diff(path[:, :2], axis=0).T).sum()


def test_open_ground_gives_the_straight_line_at_any_angle():
    """A goal not on a multiple of 45 degrees is reached in one straight run."""
    _, path = made(ThetaStar, grid(), (0.55, 0.55), (4.55, 1.55))
    assert length(path) == pytest.approx(math.hypot(4.0, 1.0))
    assert path[0, :2] == pytest.approx((0.55, 0.55))
    assert path[-1] == pytest.approx((4.55, 1.55, 0.5))
    assert np.ptp(path[:, 2][:-1]) < 1e-9  # one heading all the way
    _, bent = made(AStar, grid(), (0.55, 0.55), (4.55, 1.55))
    assert length(bent) > length(path) + 0.05


def test_the_path_is_given_at_one_point_for_each_cell_width():
    """No gap between points is longer than a cell, so a controller can follow it."""
    _, path = made(ThetaStar, grid(), (0.55, 0.55), (4.55, 1.55))
    assert np.hypot(*np.diff(path[:, :2], axis=0).T).max() <= 0.1 + 1e-9


def test_round_a_wall_it_is_no_longer_than_a_star_and_crosses_no_blocked_cell():
    """The path uses the gap, and every cell a segment crosses is free."""
    data = walled()
    costmap = Costmap(data, 0.1)
    _, path = made(ThetaStar, data, (0.55, 0.55), (4.55, 0.55))
    _, grid_path = made(AStar, data, (0.55, 0.55), (4.55, 0.55))
    assert length(path) <= length(grid_path) + 1e-9
    assert max(path[:, 1]) > 2.4  # through the gap above the wall
    for a, b in zip(path[:-1], path[1:]):
        rows, cols = costmap.line_cells(a[:2], b[:2])
        assert (data[rows, cols] < INSCRIBED).all()


def test_no_way_gives_an_empty_path_and_counts_the_work():
    """A wall with no gap gives no path, and the search is counted all the same."""
    data = grid()
    data[:, 25] = LETHAL
    planner, path = made(ThetaStar, data, (0.55, 0.55), (4.55, 0.55))
    assert path.shape == (0, 3)
    assert planner.expansions > 0


def test_a_start_in_a_blocked_cell_is_allowed_as_for_a_star():
    """A robot against a wall can sit in a blocked cell, and still leave it."""
    data = grid()
    data[5, 5] = LETHAL
    _, path = made(ThetaStar, data, (0.55, 0.55), (2.55, 0.55))
    assert len(path) > 0
    _, path = made(ThetaStar, data, (0.55, 0.55), (0.65, 0.55))
    assert len(path) > 0
    _, path = made(ThetaStar, grid(), (0.55, 0.55), (0.55, 0.55))
    assert len(path) == 2  # start and goal in one cell


def test_it_does_not_squeeze_between_two_blocked_cells_that_meet_at_a_corner():
    """Two blocked cells on a diagonal close the corner between them."""
    data = grid()
    data[10, 11] = data[11, 10] = LETHAL
    _, path = made(ThetaStar, data, (1.05, 1.05), (1.15, 1.15))
    assert length(path) > math.hypot(0.1, 0.1) + 0.05


def test_a_line_through_a_corner_needs_the_cells_beside_it_free():
    """From (0, 0) to (5, 5) the line meets six corners; a blocked side stops it."""
    free = np.zeros(36, dtype=bool)
    prices = [1.0] * 36
    assert _line_price(0, 35, 6, free.tolist(), prices) == pytest.approx(
        5 * math.sqrt(2)
    )
    side = free.copy()
    side[2 * 6 + 3] = True  # (row 2, column 3), beside the corner at (2, 2)-(3, 3)
    assert _line_price(0, 35, 6, side.tolist(), prices) is None


def test_the_price_of_a_line_is_its_length_times_the_mean_price_of_what_it_enters():
    """Five cells entered, priced 1, 3, 1, 3 and 3, give a mean of 2.2 over 5 widths."""
    prices = [
        9.0,
        1.0,
        3.0,
        1.0,
        3.0,
        3.0,
    ]  # the first cell, where it starts, is not counted
    shut = [False] * 6
    assert _line_price(0, 5, 6, shut, prices) == pytest.approx(5 * 2.2)


def test_the_settings_are_those_of_a_star_without_connectivity():
    """The search always moves to eight neighbours, so there is no setting for it."""
    assert ThetaStar().connectivity == 8
    with pytest.raises(TypeError):
        ThetaStar(connectivity=4)  # pylint: disable=unexpected-keyword-arg
    with pytest.raises(ValueError, match="cost_weight"):
        ThetaStar(cost_weight=-1.0)


def test_a_message_names_theta_star_and_not_a_star(caplog):
    """A blocked goal is reported under the planner's own name."""
    data = grid()
    data[5, 20] = LETHAL
    made(ThetaStar, data, (0.55, 0.55), (2.05, 0.55))
    assert "ThetaStar: the goal cell" in caplog.text
    planner = ThetaStar()
    with pytest.raises(ValueError, match="ThetaStar is not configured"):
        planner.plan(pose(0, 0), pose(1, 1))
    with pytest.raises(ValueError, match="ThetaStar needs a costmap"):
        planner.configure(None)


@pytest.mark.parametrize("seed", range(4))
def test_on_a_cluttered_map_it_finds_a_path_when_a_star_does_and_crosses_no_block(seed):
    """Scattered blocks make cells reached by a dearer way first, then a cheaper one."""
    rng = np.random.default_rng(seed)
    data = np.where(rng.random((40, 40)) < 0.2, LETHAL, 0).astype(np.uint8)
    data[:3, :3] = data[-3:, -3:] = 0
    costmap = Costmap(data, 0.1)
    start, goal = (0.15, 0.15), (3.85, 3.85)
    _, grid_path = made(AStar, data, start, goal)
    planner, path = made(ThetaStar, data, start, goal)
    assert (len(path) > 0) == (len(grid_path) > 0)
    for a, b in zip(path[:-1], path[1:]):
        rows, cols = costmap.line_cells(a[:2], b[:2])
        assert (data[rows, cols] < INSCRIBED).all()
    assert planner.expansions > 0
