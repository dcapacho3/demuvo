"""Tests for the check that a world runs the same way twice."""

import itertools
from dataclasses import replace
from pathlib import Path

import pytest

from demuvo import Twist
from demuvo.run.cli import main
from demuvo.run.determinism import first_difference
from demuvo.world import load_world

EXAMPLES = Path(__file__).resolve().parents[4] / "examples"
DEMO = EXAMPLES / "worlds" / "demo.toml"
ACTORS = EXAMPLES / "worlds" / "actors.toml"
CALLS = itertools.count()


class Drifting:
    """A controller that gives a new speed at every call, so no two runs match."""

    def command(self, _obs):
        """A speed that grows with a counter shared by every run."""
        return Twist(vx=0.1 * next(CALLS) % 0.5)


def drifting(world):
    """The world with its first robot driven by `Drifting`."""
    robot = replace(
        world.robots[0],
        controller="demuvo.run.tests.test_determinism:Drifting",
        controller_params={},
    )
    return replace(world, robots=(robot, *world.robots[1:]))


def test_a_world_that_repeats_matches_at_every_step():
    """The demo world, run twice for one second, gives no difference."""
    steps, found = first_difference(load_world(DEMO), 1.0)
    assert found is None
    assert steps == 100


def test_the_poses_of_actors_are_compared_too():
    """A world with actors runs the same twice."""
    _, found = first_difference(load_world(ACTORS), 1.0)
    assert found is None


def test_a_run_that_ends_early_stops_the_check():
    """The check ends at the tasks' end, before the limit."""
    steps, found = first_difference(load_world(DEMO), 500.0)
    assert found is None
    assert steps < 50_000


def test_a_controller_that_changes_between_runs_is_found():
    """The first step with a different pose is named, with the robot."""
    steps, found = first_difference(drifting(load_world(DEMO)), 5.0)
    assert found is not None
    assert found.body == "r1"
    assert found.step == steps
    assert found.time == pytest.approx(steps * 0.01)


def test_the_command_prints_a_match(capsys):
    """--verify-determinism says the runs match, and exits 0."""
    assert main([str(DEMO), "--verify-determinism", "--limit", "1"]) == 0
    assert f"{DEMO}: the two runs match at all 100 steps\n" == capsys.readouterr().out


def test_the_command_names_the_step_that_differs(monkeypatch, capsys):
    """A difference is printed with its step, time and robot, and exits 1."""
    monkeypatch.setattr(
        "demuvo.run.cli.load_world", lambda path: drifting(load_world(path))
    )
    assert main([str(DEMO), "--verify-determinism", "--limit", "1"]) == 1
    assert "the runs differ at step" in capsys.readouterr().out


def test_the_command_needs_a_file_and_a_positive_limit(capsys):
    """The two refusals are in plain words."""
    assert main(["--verify-determinism"]) == 1
    assert "needs a world file" in capsys.readouterr().err
    assert main([str(DEMO), "--verify-determinism", "--limit", "0"]) == 1
    assert "--limit must be above 0" in capsys.readouterr().err
