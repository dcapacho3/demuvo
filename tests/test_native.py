"""The planner that calls a C++ or Rust library gives the path of the Python example."""

import dataclasses
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from robomath import Transform2D

from demuvo import Costmap, Run, load_world
from demuvo.costmap import LETHAL
from demuvo.planners import Native

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
NATIVE = EXAMPLES / "native"
needs_gpp = pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
needs_cargo = pytest.mark.skipif(shutil.which("cargo") is None, reason="needs cargo")
needs_gcc = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")


@pytest.fixture(scope="session", name="cpp")
def cpp_library(tmp_path_factory):
    """The C++ example, built once."""
    lib = tmp_path_factory.mktemp("cpp") / "libbfs.so"
    source = str(NATIVE / "bfs.cpp")
    subprocess.run(
        ["g++", "-O2", "-shared", "-fPIC", "-o", str(lib), source], check=True
    )
    return lib


@pytest.fixture(scope="session", name="rust")
def rust_library(tmp_path_factory):
    """The Rust example, built once."""
    target = tmp_path_factory.mktemp("rust")
    subprocess.run(
        ["cargo", "build", "--release", "--target-dir", str(target)],
        cwd=NATIVE / "rust",
        check=True,
        capture_output=True,
    )
    return target / "release" / "libbfs.so"


def pose(x, y, yaw=0.0):
    """A pose from (x, y, angle)."""
    return Transform2D.from_xyt((x, y, yaw))


def walled(gap=True):
    """A costmap with a wall at x = 2.5 m, with a gap at the top if asked."""
    data = np.zeros((30, 50), np.uint8)
    data[: 25 if gap else 30, 25] = LETHAL
    return Costmap(data, 0.1)


def planned(library, costmap, start, goal, **settings):
    """The path of a `Native` planner over the costmap."""
    planner = Native(str(library), **settings)
    planner.configure(costmap)
    return planner.plan(pose(*start), pose(*goal, 0.5))


@pytest.fixture(name="python_example")
def breadth_first(monkeypatch):
    """The Python planner the two libraries copy."""
    monkeypatch.syspath_prepend(str(EXAMPLES / "plugins"))
    module = __import__("breadth_first")
    yield module.BreadthFirst
    sys.modules.pop("breadth_first")


@needs_gpp
def test_the_cpp_planner_gives_the_path_of_the_python_example(cpp, python_example):
    """Same search, same order of steps, so the same path to the last digit."""
    costmap = walled()
    reference = python_example()
    reference.configure(costmap)
    want = reference.plan(pose(0.55, 0.55), pose(4.55, 0.55, 0.5))
    got = planned(cpp, costmap, (0.55, 0.55), (4.55, 0.55))
    assert got.shape == (81, 3)
    assert got == pytest.approx(want)


@needs_cargo
def test_the_rust_planner_gives_the_same_path_as_the_cpp_one(rust, python_example):
    """The Rust copy of the search agrees with the Python one."""
    costmap = walled()
    reference = python_example()
    reference.configure(costmap)
    want = reference.plan(pose(0.55, 0.55), pose(4.55, 0.55, 0.5))
    assert planned(rust, costmap, (0.55, 0.55), (4.55, 0.55)) == pytest.approx(want)


@needs_gpp
def test_no_way_and_a_path_too_long_for_the_room_give_an_empty_path(cpp, caplog):
    """A wall with no gap, and a room of 10 cells for a path of 81."""
    shut = planned(cpp, walled(gap=False), (0.55, 0.55), (4.55, 0.55))
    assert shut.shape == (0, 3)
    short = planned(cpp, walled(), (0.55, 0.55), (4.55, 0.55), max_cells=10)
    assert short.shape == (0, 3)
    assert "found no path from cell (5, 5) to cell (5, 45)" in caplog.text


@needs_gpp
def test_a_start_or_goal_off_the_map_gives_no_path(cpp, caplog):
    """The cells are never asked for outside the grid."""
    assert planned(cpp, walled(), (0.55, 0.55), (9.0, 0.55)).shape == (0, 3)
    assert planned(cpp, walled(), (-1.0, 0.55), (1.0, 0.55)).shape == (0, 3)
    assert "the goal (9.00, 0.55) is off the map" in caplog.text
    assert "the start (-1.00, 0.55) is off the map" in caplog.text


@needs_gpp
def test_start_and_goal_in_one_cell_give_the_two_points(cpp):
    """A path of one cell is the start and the goal."""
    path = planned(cpp, walled(), (0.51, 0.55), (0.58, 0.55))
    assert path[:, :2].tolist() == [[0.51, 0.55], [0.58, 0.55]]


@needs_gpp
def test_a_planner_that_is_not_configured_or_has_no_costmap_says_so(cpp):
    """Both are plain errors."""
    planner = Native(str(cpp))
    with pytest.raises(ValueError, match="not configured"):
        planner.plan(pose(0, 0), pose(1, 1))
    with pytest.raises(ValueError, match="needs a costmap"):
        planner.configure(None)


@needs_gpp
def test_a_library_that_is_missing_or_lacks_the_function_is_refused(cpp, tmp_path):
    """Opening and looking up happen when the planner is built."""
    with pytest.raises(ValueError, match="cannot open the library"):
        Native(str(tmp_path / "nothing.so"))
    with pytest.raises(AttributeError):
        Native(str(cpp), function="nothing")
    with pytest.raises(ValueError, match="max_cells"):
        Native(str(cpp), max_cells=0)


@needs_gcc
def test_a_function_that_gives_cells_that_do_not_run_start_to_goal_is_an_error(
    tmp_path,
):
    """It says that the cells are wrong, with the cells it should have joined."""
    source = tmp_path / "bad.c"
    source.write_text(
        "int plan(const unsigned char *c, int r, int k, int a, int b, int d, int e,"
        " int *out, int n) { out[0] = 1; out[1] = 1; return 1; }\n"
    )
    lib = tmp_path / "libbad.so"
    subprocess.run(["gcc", "-shared", "-fPIC", "-o", str(lib), str(source)], check=True)
    with pytest.raises(ValueError, match="do not run from the start cell"):
        planned(lib, walled(), (0.55, 0.55), (4.55, 0.55))


@needs_gpp
def test_a_robot_drives_to_its_goal_along_a_cpp_path(cpp, monkeypatch):
    """The plugin race world with its first robot planning in C++."""
    monkeypatch.syspath_prepend(str(EXAMPLES / "plugins"))
    world = load_world(EXAMPLES / "worlds" / "plugins.toml")
    robot = dataclasses.replace(
        world.robots[0],
        planner="demuvo.planners:Native",
        planner_params={"library": str(cpp)},
    )
    run = Run(dataclasses.replace(world, robots=(robot, *world.robots[1:])))
    assert run.until_done(120.0)
    assert run.result()[-1] == "0 collisions"
    for name in ("breadth_first", "turn_then_drive"):
        sys.modules.pop(name, None)


@needs_gpp
def test_the_example_world_runs_once_the_library_is_built(cpp):
    """examples/native/native.toml with the library path pointed at the test build."""
    world = load_world(NATIVE / "native.toml")
    robot = world.robots[0]
    assert robot.planner_params == {"library": "examples/native/libbfs.so"}
    robot = dataclasses.replace(robot, planner_params={"library": str(cpp)})
    run = Run(dataclasses.replace(world, robots=(robot,)))
    assert run.until_done(120.0)
