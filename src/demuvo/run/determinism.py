"""Check that a world runs the same way twice.

Two runs of one world start side by side and step together. The first step at
which a pose of a robot or an actor differs, in even the last bit, is the answer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..runner import Run
from ..world import World


@dataclass(frozen=True)
class Difference:
    """Where two runs of one world first parted.

    Attributes:
        step: the number of steps taken when they differed.
        time: simulated seconds at that step.
        body: the robot or actor whose pose differed.
    """

    step: int
    time: float
    body: str


def first_difference(world: World, limit: float) -> tuple[int, Difference | None]:
    """Run a world twice and compare every pose at every step.

    Both runs stop when their tasks are done or `limit` simulated seconds pass.

    Args:
        world: the world to run.
        limit: simulated seconds after which the check ends.

    Returns:
        The number of steps compared, and the first difference, or None if the
        two runs matched at every step.
    """
    first, second = Run(world), Run(world)
    while not first.finished and first.time < limit:
        first.step()
        second.step()
        for poses, others in (
            (first.poses, second.poses),
            (first.actor_poses, second.actor_poses),
        ):
            for name, pose in poses.items():
                if not np.array_equal(pose, others[name]):
                    steps = first.sim.steps
                    return steps, Difference(steps, first.time, name)
    return first.sim.steps, None
