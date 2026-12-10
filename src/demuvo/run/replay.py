"""Play a recorded run in the window, forward and back.

A replay is a `Run` whose poses come from a trace and not from a simulation. The
window draws it as it draws a run, and a session adds a step back and a scrubber.
It shows what was recorded - the robots, the actors, the paths - and not what a robot
sensed: a replay has no lidar scans and no local costmap, and its result and metrics
are empty, since nothing is judged.
"""

from __future__ import annotations

import numpy as np
from robomath import Transform2D

from ..runner import Beams, Run
from .trace import Trace


class Replay(Run):
    """A recorded run, at one frame.

    Args:
        trace: what `record` gave, or `Trace.load`.

    Attributes:
        trace: the recorded run.
        frame: how many steps into the run it is now.
    """

    def __init__(self, trace: Trace) -> None:
        """Load the trace's world and stand at its first frame."""
        self.trace = trace
        self.frame = 0
        super().__init__(trace.world(), dt=trace.dt)

    @property
    def frames(self) -> int:
        """How many frames the run has; the last is `frames - 1`."""
        return self.trace.frames

    def reset(self) -> None:
        """Go back to the first frame."""
        super().reset()
        self.seek(0)

    def seek(self, frame: int) -> None:
        """Go to a frame, counted in steps from the start.

        A frame outside the run is taken to the nearest end.
        """
        self.frame = min(max(int(frame), 0), self.frames - 1)
        self.sim.steps = self.frame
        for index, name in enumerate(self.trace.names):
            self.sim.poses[name] = Transform2D.from_xyt(
                self.trace.poses[self.frame, index]
            )

    def step(self, count: int = 1) -> None:
        """Move `count` frames on, or back if it is negative."""
        self.seek(self.frame + count)

    @property
    def finished(self) -> bool:
        """True at the last frame."""
        return self.frame == self.frames - 1

    def path(self, name: str) -> np.ndarray | None:
        """The path the robot held at this frame, or None if it had none yet."""
        self._robot(name)
        return self.trace.path_at(name, self.frame)

    def scans(self, name: str) -> list[Beams]:
        """Nothing: a trace does not hold what a sensor read."""
        self._robot(name)
        return []

    def local_costmap(self, name: str) -> None:
        """Nothing: a trace does not hold what a robot built from its scans."""
        self._robot(name)

    def result(self) -> list[str]:
        """Nothing: a replay judges nothing."""
        return []

    def metrics(self, world: str = "") -> list[dict]:
        """Nothing: a replay measures nothing."""
        return []
