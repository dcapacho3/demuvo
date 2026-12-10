"""Tests for `demuvo new`: each starter file runs as written."""

import dataclasses
import sys
from pathlib import Path

import pytest

from demuvo import Run, load_world
from demuvo.run.cli import main

DEMO = Path(__file__).resolve().parents[4] / "examples" / "worlds" / "demo.toml"
CLASSES = {
    "planner": "StarterPlanner",
    "smoother": "StarterSmoother",
    "controller": "StarterController",
}


@pytest.mark.parametrize("kind", CLASSES)
def test_a_starter_file_runs_the_demo_robot_to_its_goal(kind, tmp_path, monkeypatch):
    """Planner, smoother and controller each drive the demo robot as written."""
    name = f"starter_{kind}"
    assert main(["new", kind, name, "--dir", str(tmp_path)]) == 0
    monkeypatch.syspath_prepend(str(tmp_path))
    world = load_world(DEMO)
    robot = world.robots[0]
    path = f"{name}:{CLASSES[kind]}"
    if kind == "controller":
        robot = dataclasses.replace(robot, controller=path, controller_params={})
    elif kind == "planner":
        robot = dataclasses.replace(robot, planner=path)
    else:
        robot = dataclasses.replace(
            robot, planner="demuvo.planners:AStar", smoother=path
        )
    run = Run(dataclasses.replace(world, robots=(robot,)))
    assert run.until_done(120.0)
    sys.modules.pop(name)


def test_the_command_says_how_to_use_the_file(tmp_path, capsys):
    """The line names the file, the setting to write and the folder for PYTHONPATH."""
    assert main(["new", "planner", "my_planner", "--dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert 'planner = "my_planner:MyPlanner"' in out and str(tmp_path) in out
    assert (tmp_path / "my_planner.py").read_text().count("MyPlanner") == 2


def test_a_bad_name_a_file_that_is_there_and_a_missing_folder_are_refused(
    tmp_path, capsys
):
    """Each says what is wrong, and exits with 1."""
    assert main(["new", "planner", "my-planner", "--dir", str(tmp_path)]) == 1
    assert main(["new", "planner", "class", "--dir", str(tmp_path)]) == 1
    assert "is not a module name" in capsys.readouterr().err
    assert main(["new", "planner", "one", "--dir", str(tmp_path)]) == 0
    assert main(["new", "planner", "one", "--dir", str(tmp_path)]) == 1
    assert "is there already" in capsys.readouterr().err
    assert main(["new", "planner", "two", "--dir", str(tmp_path / "none")]) == 1
    assert "No such file" in capsys.readouterr().err
