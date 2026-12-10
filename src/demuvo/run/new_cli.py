"""The `demuvo new` command - write a starter file for your own algorithm.

The file is a planner, smoother or controller that already runs, so you change one
thing at a time.
"""

from __future__ import annotations

import argparse
import keyword
import sys
from pathlib import Path

PLANNER = '''"""A planner - the smallest that works: a straight line to the goal.

Use it in a world file:

    planner = "{module}:{cls}"

and start demuvo with this folder on the path:

    PYTHONPATH=. demuvo your_world.toml
"""

import numpy as np

from demuvo.paths import along_path, with_headings


class {cls}:
    """Plan a path from the start to the goal."""

    def configure(self, costmap):
        """Keep the costmap: `costmap.data` holds a cost per cell, 253 up is blocked."""
        self.costmap = costmap

    def plan(self, start, goal):
        """The path as an array of (x, y, angle) rows; no rows if there is none."""
        ends = np.array([start.translation, goal.translation])
        points = along_path(ends, 0.05)  # points close together, as controllers expect
        return with_headings(points, goal.xyt[2])
'''

SMOOTHER = '''"""A smoother - the smallest that works: it returns the path as it is.

Use it in a world file, beside a planner:

    smoother = "{module}:{cls}"

and start demuvo with this folder on the path:

    PYTHONPATH=. demuvo your_world.toml
"""


class {cls}:
    """Improve the path a planner made."""

    def configure(self, costmap):
        """Keep the costmap: `costmap.data` holds a cost per cell, 253 up is blocked."""
        self.costmap = costmap

    def smooth(self, path):
        """A better path of (x, y, angle) rows, from the same start to the same goal."""
        return path
'''

CONTROLLER = '''"""A controller - the smallest that works: face the goal, drive, turn.

Use it in a world file:

    controller = "{module}:{cls}"
    controller_params = {{ speed = 0.5 }}

and start demuvo with this folder on the path:

    PYTHONPATH=. demuvo your_world.toml
"""

import math

from robomath import wrap_angle

from demuvo import Twist


class {cls}:
    """Face the goal, drive at it, and turn to the goal's angle there."""

    def __init__(self, speed=0.5, turn_gain=2.0):
        """Keep the settings; each number with a default shows in the window's form."""
        self.speed, self.turn_gain = speed, turn_gain

    def command(self, obs):
        """The Twist for this step: `obs.pose`, `obs.path`, `obs.goal` say where."""
        if len(obs.path) == 0:
            return Twist()
        x, y, yaw = obs.pose.xyt
        gx, gy = obs.goal.translation
        distance = math.hypot(gx - x, gy - y)
        if distance <= obs.goal_tolerance[0]:
            left = float(wrap_angle(obs.goal.xyt[2] - yaw))
            if abs(left) <= obs.goal_tolerance[1]:
                return Twist()
            return Twist(wz=self.turn_gain * left)
        error = float(wrap_angle(math.atan2(gy - y, gx - x) - yaw))
        turn = self.turn_gain * error
        if abs(error) > 0.5:
            return Twist(wz=turn)
        return Twist(vx=min(self.speed, distance), wz=turn)
'''

TEMPLATES = {"planner": PLANNER, "smoother": SMOOTHER, "controller": CONTROLLER}


def main(argv: list[str]) -> int:
    """Write the file; 0 on success, 1 if the name is wrong or the file is there."""
    parser = argparse.ArgumentParser(
        prog="demuvo new",
        description="Write a starter file for your own planner, smoother or "
        "controller. It runs as it is; change it one thing at a time.",
    )
    parser.add_argument("kind", choices=sorted(TEMPLATES))
    parser.add_argument(
        "name", help="the module name, in lower case, such as my_planner"
    )
    parser.add_argument("--dir", default=".", help="where to write it (default here)")
    args = parser.parse_args(argv)
    if not args.name.isidentifier() or keyword.iskeyword(args.name):
        print(f"demuvo new: '{args.name}' is not a module name", file=sys.stderr)
        return 1
    path = Path(args.dir) / f"{args.name}.py"
    if path.exists():
        print(f"demuvo new: {path} is there already", file=sys.stderr)
        return 1
    cls = "".join(part.capitalize() for part in args.name.split("_"))
    text = TEMPLATES[args.kind].format(module=args.name, cls=cls)
    try:
        path.write_text(text, encoding="utf-8")
    except OSError as error:
        print(f"demuvo new: {error}", file=sys.stderr)
        return 1
    use = f'{args.kind} = "{args.name}:{cls}"'
    print(f"{path}: use it as {use} with PYTHONPATH={args.dir}")
    return 0
