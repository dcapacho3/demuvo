"""Record a run to a file, and read it back.

A trace holds the world as text, the pose of every robot at every step, the command
each robot was given, and every path a robot held. It needs nothing else to be
played again: `Replay` shows it in the window, and a program can read the arrays.
The file is a numpy `.npz` with a version number, so a later format can be told apart.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..runner import Run
from ..verify import WorldError
from ..world import World, load_world
from ..world.save import world_text

VERSION = 1
# The part of a world file that names a map file, written as `source = "path"`.
_SOURCE = re.compile(r'(\bsource = )("(?:[^"\\]|\\.)*")')


@dataclass(frozen=True)
class Trace:  # pylint: disable=too-many-instance-attributes
    """A recorded run.

    Attributes:
        text: the world, as the text of a world file.
        base: the folder the world's file names are relative to.
        dt: the length of a step in seconds.
        names: the robots, in the order of the arrays.
        poses: shape (frames, robots, 3), the (x, y, angle) of each robot after 0, 1,
            2 ... steps, so one more frame than steps.
        commands: shape (steps, robots, 3), the (vx, vy, wz) given to each robot at
            each step; zeros for a robot nothing drives.
        paths: each path a robot was given, as (frame, robot name, array of shape
            (N, 3)), in order; a path holds from its frame until the next one of
            that robot.
    """

    text: str
    base: str
    dt: float
    names: tuple[str, ...]
    poses: np.ndarray
    commands: np.ndarray
    paths: tuple[tuple[int, str, np.ndarray], ...]

    @property
    def frames(self) -> int:
        """The number of poses recorded, one more than the number of steps."""
        return len(self.poses)

    def world(self) -> World:
        """The world of the run, loaded from the text.

        A map file the world names is looked for where it was when the run was
        recorded.
        """

        def absolute(match: re.Match) -> str:
            name = json.loads(match.group(2))
            return match.group(1) + json.dumps(os.path.normpath(Path(self.base, name)))

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "world.toml"
            path.write_text(_SOURCE.sub(absolute, self.text), encoding="utf-8")
            return load_world(path)

    def path_at(self, name: str, frame: int) -> np.ndarray | None:
        """The path a robot held at a frame, or None if it had none yet."""
        held = None
        for at, robot, path in self.paths:
            if robot == name and at <= frame:
                held = path
        return held

    def save(self, destination: str | os.PathLike) -> Path:
        """Write the trace to a file and return its path; a file there is replaced."""
        path = Path(destination)
        lengths = [len(p) for *_, p in self.paths]
        with open(path, "wb") as file:
            np.savez_compressed(
                file,
                version=VERSION,
                text=self.text,
                base=self.base,
                dt=self.dt,
                names=np.array(self.names),
                poses=self.poses,
                commands=self.commands,
                path_frames=np.array([f for f, *_ in self.paths], dtype=int),
                path_robots=np.array([self.names.index(n) for _, n, _ in self.paths]),
                path_lengths=np.array(lengths, dtype=int),
                path_points=np.concatenate([p for *_, p in self.paths])
                if self.paths
                else np.empty((0, 3)),
            )
        return path

    @classmethod
    def load(cls, source: str | os.PathLike) -> Trace:
        """Read a trace file.

        Raises:
            WorldError: if the file is not a trace, or of a version this demuvo
                does not read.
            OSError: if the file cannot be read.
        """
        try:
            with np.load(source, allow_pickle=False) as data:
                if int(data["version"]) != VERSION:
                    raise WorldError(
                        f"trace version {int(data['version'])}, not {VERSION}"
                    )
                names = tuple(np.asarray(data["names"]).astype(str).tolist())
                ends = np.cumsum(data["path_lengths"])
                points = np.split(data["path_points"], ends[:-1])
                paths = tuple(
                    (int(f), names[int(r)], p)
                    for f, r, p in zip(data["path_frames"], data["path_robots"], points)
                )
                return cls(
                    str(data["text"]),
                    str(data["base"]),
                    float(data["dt"]),
                    names,
                    data["poses"],
                    data["commands"],
                    paths,
                )
        except (KeyError, ValueError) as error:
            if isinstance(error, WorldError):
                raise
            raise WorldError(f"{source}: not a demuvo trace file ({error})") from error


def record(source: str | os.PathLike | World, limit: float) -> Trace:
    """Run a world to the end of its tasks, or for `limit` seconds, and record it.

    Args:
        source: a world file, or a world.
        limit: simulated seconds after which the recording stops.
    """
    run = Run(source)
    names = tuple(run.sim.robots)
    base = (
        Path(source).resolve().parent if not isinstance(source, World) else Path.cwd()
    )
    poses = [[run.sim.poses[n].xyt for n in names]]
    commands, paths, held = [], [], {}
    while not run.finished and run.time < limit:
        given = run.nav(run.sim)
        for name, path in run.nav.paths.items():
            if held.get(name) is not path:
                held[name] = path
                paths.append((run.sim.steps, name, np.array(path)))
        commands.append([_row(given.get(n)) for n in names])
        run.sim.step(given)
        poses.append([run.sim.poses[n].xyt for n in names])
    shape = (len(commands), len(names), 3)
    return Trace(
        world_text(run.world, base),
        str(base),
        run.sim.dt,
        names,
        np.array(poses),
        np.array(commands).reshape(shape),
        tuple(paths),
    )


def _row(twist) -> list[float]:
    """The (vx, vy, wz) of a command, zeros if there is none."""
    return [0.0, 0.0, 0.0] if twist is None else [twist.vx, twist.vy, twist.wz]
