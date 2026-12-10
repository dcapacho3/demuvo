"""Tests for the Stanley controller."""

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from demuvo import Ackermann, Run, Stanley, Twist, load_world

from .observations import look, see

CAR = Ackermann().limits()
EXAMPLES = Path(__file__).resolve().parents[4] / "examples" / "worlds"


def beside(offset):
    """A straight path along x at height `offset`, and the goal at its end."""
    xs = np.linspace(0.0, 6.0, 121)
    return np.column_stack([xs, np.full(121, offset), np.zeros(121)])


def test_on_the_path_and_facing_along_it_it_drives_straight_at_the_set_speed():
    """No heading error and no cross-track error: no turn."""
    command = Stanley().command(
        look((1.0, 0.0, 0.0), (6.0, 0.0, 0.0), path=beside(0.0))
    )
    assert (command.vx, command.wz) == pytest.approx((0.5, 0.0))


def test_a_path_to_the_left_turns_left_and_to_the_right_turns_right():
    """The cross-track term steers toward the path from either side."""
    left = Stanley().command(look((1.0, 0.0, 0.0), (6.0, 0.2, 0.0), path=beside(0.2)))
    right = Stanley().command(
        look((1.0, 0.0, 0.0), (6.0, -0.2, 0.0), path=beside(-0.2))
    )
    assert left.wz > 0.0 > right.wz
    assert left.wz == pytest.approx(-right.wz)


def test_a_heading_error_is_steered_out_when_on_the_line():
    """On the line but pointing off it: turn back toward the path's direction."""
    up = Stanley().command(look((1.0, 0.0, 0.3), (6.0, 0.0, 0.0), path=beside(0.0)))
    down = Stanley().command(look((1.0, 0.0, -0.3), (6.0, 0.0, 0.0), path=beside(0.0)))
    assert up.wz < 0.0 < down.wz


def test_the_steering_angle_is_limited_and_a_car_is_kept_inside_its_cone():
    """A path far to the side asks for more than max_steer; a car gets its own bound."""
    far = beside(3.0)
    free = Stanley(speed=1.0, wheelbase=0.4, max_steer=0.5).command(
        look((1.0, 0.0, 0.0), (6.0, 3.0, 0.0), path=far)
    )
    assert free.wz == pytest.approx(1.0 * math.tan(0.5) / 0.4)
    car = Stanley(speed=1.0, wheelbase=0.4, max_steer=0.9).command(
        see((1.0, 0.0, 0.0), (6.0, 3.0, 0.0), CAR, path=far)
    )
    assert car.wz == pytest.approx(CAR.max_w(car.vx))


def test_the_speed_falls_toward_the_goal_but_not_below_the_tolerance_share():
    """Near the goal the speed follows the distance, with a floor from the tolerance."""
    path = beside(0.0)
    near = Stanley().command(look((5.7, 0.0, 0.0), (6.0, 0.0, 0.0), path=path))
    assert near.vx == pytest.approx(0.3)
    # A car still short of its angle inside the tolerance keeps 0.1 m/s: the
    # tolerance 0.1 m times approach_gain 1.
    close = Stanley().command(see((5.95, 0.0, 0.5), (6.0, 0.0, 0.0), CAR, path=path))
    assert close.vx == pytest.approx(0.1)


def test_at_the_goal_it_stops_and_a_robot_that_can_turn_turns_to_the_goal_angle():
    """In the tolerance: stop, then turn on the spot until the angle is met."""
    path = beside(0.0)
    turn = Stanley().command(look((6.0, 0.0, 0.0), (6.0, 0.0, 1.0), path=path))
    assert (turn.vx, turn.wz) == pytest.approx((0.0, 1.0))  # capped by rotate_speed
    small = Stanley().command(look((6.0, 0.0, 0.8), (6.0, 0.0, 1.0), path=path))
    assert small.wz == pytest.approx(0.4)
    done = Stanley().command(look((6.0, 0.0, 0.95), (6.0, 0.0, 1.0), path=path))
    assert done == Twist()
    off = Stanley(rotate_to_goal=False).command(
        look((6.0, 0.0, 0.0), (6.0, 0.0, 1.0), path=path)
    )
    assert off == Twist()


def test_a_car_at_the_goal_drives_on_until_its_angle_is_met_or_it_has_passed_it():
    """It cannot turn on the spot: aligned stops, passed stops, otherwise it goes on."""
    path = beside(0.0)
    goal = (6.0, 0.0, 0.0)
    aligned = Stanley().command(see((5.95, 0.0, 0.05), goal, CAR, path=path))
    assert aligned == Twist()
    passed = Stanley().command(see((6.0, 0.05, 1.0), goal, CAR, path=path))
    assert passed == Twist()
    going = Stanley().command(see((5.95, 0.0, 0.5), goal, CAR, path=path))
    assert going.vx > 0.0


def test_an_empty_path_stands_still_and_a_path_with_no_goal_is_an_error():
    """The two special cases of every controller."""
    assert (
        Stanley().command(look((1, 1, 0), (5, 1, 0), path=np.empty((0, 3)))) == Twist()
    )
    obs = dataclasses.replace(look((1, 1, 0), (5, 1, 0)), goal=None)
    with pytest.raises(ValueError, match="needs a goal"):
        Stanley().command(obs)


def test_a_path_of_one_point_or_of_repeated_points_gives_no_steering_from_it():
    """With no direction to follow, the robot drives straight."""
    for path in (np.array([[3.0, 0.0, 0.0]]), np.array([[3.0, 0.0, 0.0]] * 3)):
        command = Stanley().command(look((1.0, 0.0, 0.0), (6.0, 0.0, 0.0), path=path))
        assert (command.vx, command.wz) == pytest.approx((0.5, 0.0))


def test_a_repeated_point_on_the_path_is_skipped():
    """A zero-length part has no direction, and the nearest real part is used."""
    path = np.vstack([beside(0.0)[:60], beside(0.0)[59:60], beside(0.0)[60:]])
    command = Stanley().command(look((1.0, 0.0, 0.0), (6.0, 0.0, 0.0), path=path))
    assert command.wz == pytest.approx(0.0)


def test_the_front_axle_past_the_path_end_still_follows_the_last_part_as_a_line():
    """Beyond the last point the line goes on, so the cross-track error is real."""
    path = beside(0.0)[:41]  # ends at x = 2
    command = Stanley(wheelbase=0.4).command(
        look((2.5, 0.3, 0.0), (6.0, 0.0, 0.0), path=path)
    )
    assert command.wz < 0.0  # back toward the line, not toward the end point's side


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"speed": 0.0}, "speed"),
        ({"gain": -1.0}, "gain"),
        ({"softening": -0.1}, "softening"),
        ({"wheelbase": 0.0}, "wheelbase"),
        ({"max_steer": math.pi / 2}, "max_steer"),
        ({"max_steer": 0.0}, "max_steer"),
    ],
)
def test_bad_settings_are_refused(options, message):
    """A bad number is refused when the controller is built."""
    with pytest.raises(ValueError, match=message):
        Stanley(**options)


def car_world(**params):
    """The example car, driven by Stanley with the car's own wheelbase."""
    world = load_world(EXAMPLES / "ackermann.toml")
    settings = {"wheelbase": 0.4, "speed": 0.6, "max_steer": 0.6} | params
    robot = dataclasses.replace(
        world.robots[0],
        controller="demuvo.controllers:Stanley",
        controller_params=settings,
    )
    return dataclasses.replace(world, robots=(robot,))


def test_a_car_drives_the_example_lap_with_stanley_and_touches_nothing():
    """Three waypoints on Dubins paths, each reached to its angle."""
    run = Run(car_world())
    assert run.until_done(120.0)
    assert run.result()[-1] == "0 collisions"


def test_a_robot_that_turns_in_place_reaches_the_demo_goal():
    """The default settings drive the demo robot to its goal."""
    world = load_world(EXAMPLES / "demo.toml")
    robot = dataclasses.replace(
        world.robots[0],
        controller="demuvo.controllers:Stanley",
        controller_params={},
    )
    run = Run(dataclasses.replace(world, robots=(robot,)))
    assert run.until_done(120.0)
