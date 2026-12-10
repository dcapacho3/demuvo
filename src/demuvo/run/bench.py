"""Run every pairing of planner, controller and model over worlds and seeds.

A benchmark file lists worlds, and for each of the parts a robot is built from a
list of choices. Every combination runs on every world under every seed, so one
file answers "which planner and controller do best on these worlds" with one
table and one CSV file. See `docs/benchmarks.md` for the format.
"""

from __future__ import annotations

import itertools
import math
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

from ..verify import WorldError, check_keys, require_key, table
from ..world import World, load_world
from .seeds import run_all

FORMAT_VERSION = 1
# The parts of a robot a grid varies, in the order the combinations nest, with the
# fields of the robot that each one sets: its name and its settings.
AXES = {
    "planner": ("planner", "planner_params"),
    "smoother": ("smoother", "smoother_params"),
    "controller": ("controller", "controller_params"),
    "model": ("model", "params"),
}
# A smoother of this name means no smoother, so a grid can compare with and without.
NO_SMOOTHER = "none"


@dataclass(frozen=True)
class Choice:
    """One value of one part of a robot.

    Attributes:
        axis: the part, a key of `AXES`.
        name: what the choice is called in the results.
        value: the class as "module:Class", or the model's name, or None for no
            smoother.
        params: the settings given to it.
    """

    axis: str
    name: str
    value: str | None
    params: dict


@dataclass(frozen=True)
class Case:
    """A world under one combination of choices.

    Attributes:
        world_name: the stem of the world's file.
        config: the choices joined with "/", or "world" if the file varies nothing.
        world: the world with the choices applied to its robots.
    """

    world_name: str
    config: str
    world: World


@dataclass(frozen=True)
class Benchmark:
    """What a benchmark file asks for.

    Attributes:
        cases: every world under every combination.
        seeds: how many seeds to run each case, from the world's own seed.
        limit: simulated seconds after which a run that is not done stops.
        jobs: how many runs go at once.
        csv: where to write every metrics row, or None for no file.
    """

    cases: tuple[Case, ...]
    seeds: int
    limit: float
    jobs: int
    csv: Path | None


def _positive(data: dict, key: str, default, label: str, whole: bool):
    """A positive whole number or number of a table, or the default."""
    value = data.get(key, default)
    kind = int if whole else (int, float)
    if isinstance(value, bool) or not isinstance(value, kind) or not value > 0:
        wording = "whole number" if whole else "number"
        raise WorldError(f"{label}: '{key}' must be a positive {wording}")
    if not math.isfinite(value):
        raise WorldError(f"{label}: '{key}' must be finite")
    return value


def _choice(axis: str, entry, label: str) -> Choice:
    """A choice from a string or a table of `class`, `params` and `name`."""
    if isinstance(entry, str):
        entry = {"class": entry}
    table(entry, label)
    check_keys(entry, {"class", "params", "name"}, label)
    value = require_key(entry, "class", label)
    if not isinstance(value, str) or not value:
        raise WorldError(f"{label}: 'class' must be a non-empty string")
    params = table(entry.get("params", {}), f"{label} params")
    name = entry.get("name", value.rpartition(":")[2])
    if not isinstance(name, str) or not name:
        raise WorldError(f"{label}: 'name' must be a non-empty string")
    if axis == "smoother" and value == NO_SMOOTHER:
        value = None
    return Choice(axis, name, value, dict(params))


def _grid(data: dict) -> list[list[Choice]]:
    """The choices of each part the file varies, as lists, in `AXES` order."""
    table(data, "grid")
    check_keys(data, set(AXES), "grid")
    axes = []
    for axis in AXES:
        if axis not in data:
            continue
        entries = data[axis]
        if not isinstance(entries, list) or not entries:
            raise WorldError(f"grid: '{axis}' must be a list with a choice or more")
        axes.append(
            [
                _choice(axis, entry, f"grid {axis} {k}")
                for k, entry in enumerate(entries, start=1)
            ]
        )
    return axes


def _apply(world: World, picks: tuple[Choice, ...]) -> World:
    """The world with each choice set on every robot that demuvo drives."""
    robots = []
    for robot in world.robots:
        changes = {}
        if robot.controller is not None:  # a robot driven from outside is left alone
            for pick in picks:
                key, params = AXES[pick.axis]
                changes |= {key: pick.value, params: dict(pick.params)}
        robots.append(replace(robot, **changes))
    return replace(world, robots=tuple(robots))


def read_benchmark(path: str | Path) -> Benchmark:
    """Read a benchmark file and build its cases.

    Worlds are named relative to the file. Each world is loaded, and every
    combination of choices is applied to it.

    Raises:
        WorldError: if the file, a world or a choice is wrong. The message says
            which table and key.
        OSError: if a file cannot be read.
    """
    path = Path(path)
    try:
        with open(path, "rb") as file:
            data = tomllib.load(file)
    except tomllib.TOMLDecodeError as error:
        raise WorldError(f"file: not valid TOML: {error}") from error
    check_keys(data, {"version", "benchmark", "grid"}, "file")
    if require_key(data, "version", "file") != FORMAT_VERSION:
        raise WorldError(f"file: version must be {FORMAT_VERSION}")
    settings = table(require_key(data, "benchmark", "file"), "benchmark")
    check_keys(settings, {"worlds", "seeds", "limit", "jobs", "csv"}, "benchmark")
    names = require_key(settings, "worlds", "benchmark")
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(n, str) and n for n in names)
    ):
        raise WorldError("benchmark: 'worlds' must be a list of file names")
    axes = _grid(data.get("grid", {}))
    csv = settings.get("csv")
    if csv is not None and (not isinstance(csv, str) or not csv):
        raise WorldError("benchmark: 'csv' must be a file name")
    seeds = _positive(settings, "seeds", 1, "benchmark", True)
    limit = _positive(settings, "limit", 120.0, "benchmark", False)
    jobs = _positive(settings, "jobs", 1, "benchmark", True)
    cases = []
    for name in names:
        world = load_world(path.parent / name)
        for picks in itertools.product(*axes):
            config = "/".join(p.name for p in picks) or "world"
            cases.append(Case(Path(name).stem, config, _apply(world, picks)))
    return Benchmark(
        tuple(cases), seeds, limit, jobs, None if csv is None else path.parent / csv
    )


def run_benchmark(bench: Benchmark, jobs: int | None = None) -> list[dict]:
    """Run every case under every seed, and give the metrics rows.

    The rows are those of `Run.metrics`, with a `config` key in front, in the
    order of the cases and then of the seeds, whatever the number of jobs.

    Args:
        bench: what to run.
        jobs: how many runs go at once; None takes the file's.
    """
    work, labels = [], []
    for case in bench.cases:
        for k in range(bench.seeds):
            world = replace(case.world, seed=case.world.seed + k)
            work.append((world, bench.limit, case.world_name))
            labels.append(case.config)
    rows = run_all(work, bench.jobs if jobs is None else jobs)
    return [
        {"config": config, **line}
        for config, row in zip(labels, rows)
        for line in row.metrics
    ]


def _mean(values: list[float]) -> float | None:
    """The mean of the numbers, or None if there are none."""
    return sum(values) / len(values) if values else None


def summarize(rows: list[dict]) -> list[dict]:
    """One line for each world and configuration, from the metrics rows.

    Only robots with a task count. `time_s` is the mean time the robots that did
    all their tasks took, and every other mean is over all of them; a number
    that no row has is None.
    """
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        if row["success"] != "":
            groups.setdefault((row["world"], row["config"]), []).append(row)
    lines = []
    for (world, config), group in groups.items():
        done = [r for r in group if r["success"] == 1]
        lines.append(
            {
                "world": world,
                "config": config,
                "runs": len(group),
                "done": len(done),
                "time_s": _mean([r["done_at_s"] for r in done]),
                "driven_m": _mean([r["driven_m"] for r in group]),
                "spl": _mean([r["spl"] for r in group]),
                "collisions": sum(r["collisions"] for r in group),
                "expansions": _mean(
                    [r["expansions"] for r in group if r["expansions"] != ""]
                ),
            }
        )
    return lines


def table_text(lines: list[dict]) -> str:
    """The summary as aligned text, one line for each world and configuration."""
    head = ("world", "config", "done", "time (s)", "driven (m)", "spl", "collisions")
    head += ("expansions",)
    body = [
        (
            line["world"],
            line["config"],
            f"{line['done']}/{line['runs']}",
            _show(line["time_s"], ".2f"),
            _show(line["driven_m"], ".2f"),
            _show(line["spl"], ".2f"),
            str(line["collisions"]),
            _show(line["expansions"], ".0f"),
        )
        for line in lines
    ]
    widths = [max(len(row[i]) for row in [head, *body]) for i in range(len(head))]
    return "\n".join(
        "  ".join(
            cell.ljust(width) if i < 2 else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(row, widths))
        ).rstrip()
        for row in [head, *body]
    )


def _show(value: float | None, form: str) -> str:
    """A number in a format, or a dash if there is none."""
    return "-" if value is None else format(value, form)
