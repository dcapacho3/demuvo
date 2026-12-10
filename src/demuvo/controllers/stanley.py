"""Stanley - steer the front axle by the heading error and the cross-track error."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from robomath import wrap_angle

from ..models import Twist
from ..plugins import check_not_negative, check_positive
from .base import Observation, car_limits


@dataclass
class Stanley:
    """Steer so the front axle returns to the path, as the Stanford car did.

    The steering angle is the angle between the robot's heading and the path's,
    plus `atan(gain * e / (softening + v))`, where `e` is the distance of the
    front axle from the path, and `v` the speed. Far from the path the second
    term turns the robot toward it; on the path the first keeps it aligned.
    The turn rate is the speed times `tan(steering) / wheelbase`, so the robot
    drives as a car does, on arcs, and does not turn on the spot until it
    reaches the goal.

    The robot's own point is the centre of its rear axle, as an `ackermann`
    robot's is, and the front axle lies `wheelbase` ahead of it. Within four
    wheelbases of the goal the point that follows the path moves back toward the
    robot's own, so the robot ends on the path and not a wheelbase past it. A
    robot that turns in place has no wheelbase of its own, so `wheelbase` is
    then the length of the lever: a short one turns sharply, a long one smoothly.

    At the goal's place a robot that can turn in place stops, then turns to the
    goal's angle if `rotate_to_goal` is on. A car cannot, so it goes on along
    the path until its angle is the goal's or it has passed the goal.

    Forward only: a path that backs up is driven as if it went forward.
    Shortcut: the nearest part of the whole path is taken each time, so a path
    that crosses itself near the robot can fool the search; upgrade when a
    planner makes such paths.

    Attributes:
        speed: forward speed in m/s on the way.
        gain: how hard it steers back to the path, per metre of cross-track
            error at one metre per second; a high gain overshoots.
        softening: speed in m/s added to the real one in the second term, so
            the term stays finite when the robot is slow.
        wheelbase: distance in metres from the robot's point to the front axle.
        max_steer: the largest steering angle, in radians, below pi / 2.
        approach_gain: forward speed per metre left to the goal, in 1/s; it
            slows the robot near the goal, but no lower than its value times the
            goal's distance tolerance, so a car keeps the speed to turn.
        rotate_to_goal: turn to the goal's angle once at the goal.
        turn_gain: turn rate per radian of error when turning on the spot, in 1/s.
        rotate_speed: largest turn rate in rad/s when turning on the spot.
    """

    speed: float = 0.5
    gain: float = 5.0
    softening: float = 0.1
    wheelbase: float = 0.3
    max_steer: float = 0.7
    approach_gain: float = 1.0
    rotate_to_goal: bool = True
    turn_gain: float = 2.0
    rotate_speed: float = 1.0

    def __post_init__(self) -> None:
        """Check the numbers."""
        check_positive(
            self,
            "speed",
            "gain",
            "wheelbase",
            "max_steer",
            "approach_gain",
            "turn_gain",
            "rotate_speed",
        )
        check_not_negative(self, "softening")
        if self.max_steer >= math.pi / 2:
            raise ValueError(f"max_steer must be below pi / 2, got {self.max_steer!r}")

    def command(self, obs: Observation) -> Twist:
        """Drive along the path, then stop, then turn to the goal's angle.

        With an empty path there is nothing to follow, so the robot stays still.

        Raises:
            ValueError: if there is a path but no goal.
        """
        if len(obs.path) == 0:
            return Twist()
        if obs.goal is None:
            raise ValueError("Stanley needs a goal to follow a path")
        x, y, yaw = obs.pose.xyt
        distance = math.dist((x, y), obs.goal.xyt[:2])
        if distance <= obs.goal_tolerance[0]:
            arrived = self._arrive(obs, x, y, yaw)
            if arrived is not None:
                return arrived
        vx = min(
            self.speed,
            max(
                self.approach_gain * distance,
                self.approach_gain * obs.goal_tolerance[0],
            ),
        )
        # Near the goal the point that follows the path comes back to the robot's own
        # point, so the rear axle, which the goal is for, ends on the path.
        lever = min(self.wheelbase, distance / 4)
        ahead = np.array([x + lever * math.cos(yaw), y + lever * math.sin(yaw)])
        heading, cross = _nearest_part(obs.path[:, :2], ahead)
        steer = float(wrap_angle(heading - yaw)) + math.atan2(
            -self.gain * cross, self.softening + vx
        )
        steer = max(-self.max_steer, min(self.max_steer, steer))
        wz = vx * math.tan(steer) / self.wheelbase
        if (car := car_limits(obs)) is not None:
            bound = car.max_w(vx)
            wz = max(-bound, min(bound, wz))
        return Twist(vx=vx, wz=wz)

    def _arrive(self, obs: Observation, x: float, y: float, yaw: float) -> Twist | None:
        """The command at the goal's place, or None to drive on along the path.

        A car cannot turn to the goal's angle on the spot, so it drives on until
        its angle is met or it has passed the goal.
        """
        error = float(wrap_angle(obs.goal.xyt[2] - yaw))
        if car_limits(obs) is None:
            if not self.rotate_to_goal or abs(error) <= obs.goal_tolerance[1]:
                return Twist()
            turn = self.turn_gain * error
            return Twist(wz=max(-self.rotate_speed, min(self.rotate_speed, turn)))
        gx, gy = obs.goal.xyt[:2]
        passed = (gx - x) * math.cos(yaw) + (gy - y) * math.sin(yaw) <= 0.0
        if abs(error) <= obs.goal_tolerance[1] or passed:
            return Twist()
        return None


def _nearest_part(path: np.ndarray, point: np.ndarray) -> tuple[float, float]:
    """The heading of the path's nearest part and the point's signed distance from it.

    The distance is positive when the point lies to the left of the path. The
    last part of the path counts as running on past its end, so a front axle
    that has gone beyond the end still sees a line to follow.
    A path of one point, or of repeated points, has no heading, so it gives 0.
    """
    if len(path) == 1:
        return 0.0, 0.0
    start, step = path[:-1], np.diff(path, axis=0)
    length2 = (step * step).sum(axis=1)
    along = ((point - start) * step).sum(axis=1) / np.where(length2 > 0, length2, 1.0)
    reach = np.ones(len(step))
    reach[-1] = (
        np.inf
    )  # the last part goes on as a ray, so the front axle past the end keeps a line
    closest = start + np.clip(along, 0.0, reach)[:, None] * step
    gap = np.hypot(*(closest - point).T)
    gap[length2 == 0] = np.inf  # a repeated point has no direction
    if not np.isfinite(gap.min()):
        return 0.0, 0.0
    i = int(gap.argmin())
    offset = point - start[i]
    cross = (step[i, 0] * offset[1] - step[i, 1] * offset[0]) / math.sqrt(length2[i])
    return math.atan2(step[i, 1], step[i, 0]), float(cross)
