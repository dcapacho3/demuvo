<p align="center">
  <img src="https://raw.githubusercontent.com/dcapacho3/demuvo/main/docs/logo.svg" alt="demuvo" width="560">
</p>

<p align="center">
  <a href="https://github.com/dcapacho3/demuvo/actions/workflows/ci_pytest.yml"><img src="https://github.com/dcapacho3/demuvo/actions/workflows/ci_pytest.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-blue" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/license-Apache%202.0-green" alt="Apache 2.0 license">
</p>

**A deterministic 2D robot simulator.**

demuvo is a flat 2D world that runs with no physics engine: robots move exactly as their
kinematic model says. A world is described in a file or drawn in a window, and each robot
is given its sensors, planner and controller. The window shows the planned path before a
robot moves, the costmap it plans on, and what its lidar sees. The same world and the same
seed always give the same run, so a result can be repeated and compared.

> **Work in progress.** demuvo is under active development and is not released yet. The
> API and the world file may still change. The [to do list](#to-do) shows what is next.

![A session in the sandbox: draw a box, a circle and a line, rename one, give the robot a
goal, drag an obstacle, and play the run.](docs/sandbox.gif)

## Installation

On Debian 13 and Ubuntu 24.04, install the two `.deb` files from the release:

```bash
sudo apt install ./python3-robomath_*.deb ./demuvo_*.deb
```

This also installs the window libraries, the launcher entry, the icon, the man page and
the examples (in `/usr/share/doc/demuvo/examples`). [docs/packaging.md](docs/packaging.md)
explains how the files are built.

From a clone, for development or other systems:

```bash
pip install -e .
sudo apt install libglfw3 libgl1      # the window; Ubuntu and Debian
```

demuvo needs Python 3.12 or later. The window uses the system's GLFW and OpenGL
(`libglfw3` and `libgl1`) and no Python package. Running without a window needs neither.

## Command line

```text
demuvo [world.toml] [options]
demuvo generate STYLE --out FILE [options]
```

| Option | Meaning |
| --- | --- |
| *(no file)* | open the sandbox with an empty world |
| `world.toml` | open the sandbox with that world |
| `--bench` | open the world fixed, as a benchmark: every run is the same |
| `--check` | check the file, print a summary, open nothing |
| `--result` | print how each task went when the window closes |
| `--metrics [FILE]` | write the run's key numbers as a CSV file when the window closes; with `--seeds`, one file for every seed |
| `--dt S` | step length in seconds, replacing the file's |
| `--seconds S` | close the window after `S` seconds |
| `--one-process` | simulate in the window's process, not in a process of its own |
| `--seeds N` | open no window; run `N` seeds to the end and print a table |
| `--jobs J`, `--limit S` | with `--seeds`: runs at once, and simulated seconds before a run stops |
| `new planner\|smoother\|controller NAME` | a subcommand: write a starter file for your own algorithm |
| `trace WORLD --out FILE`, `replay FILE` | subcommands: [record a run](#recording-a-run) and play it back |
| `bench FILE` | a subcommand: run a [benchmark file](docs/benchmarks.md) and print its table |
| `--verify-determinism` | open no window; run the world twice and compare every pose at every step, for up to `--limit` simulated seconds; exit 1 at the first difference |
| `--version` | print the installed release, then exit |
| `--install-desktop` | add demuvo and its icon to the desktop launcher, then exit |
| `generate STYLE` | draw a world from a seed and write it; see below |

`--result` prints, for each task, whether the robot reached it and when, and the distance
driven. For `examples/worlds/demo.toml` after the robot reaches the star:

```text
r1 task 1: reached at 19.26 s
r1 drove 8.86 m
```

### Drawing a world

`demuvo generate` draws a world from a seed and writes it to a file. There are four
styles: `field` is clutter from a smooth random field, `rooms` is a building of rooms
joined by corridors, `caves` is caverns worn out of noise, and `maze` is a maze of
corridors, with loops if `--loops` asks for them.

```bash
demuvo generate caves --size 20 14 --seed 5 --radius 0.25 --pair --out cave5.toml
demuvo cave5.toml
```

What a style draws is sized by the robot that will drive it, so a corridor, a cave
and the room round a start are as wide as that robot needs and no narrower. Say
which robot with `--radius`, or with `--from base.toml`, whose widest robot is taken
and whose robots, tasks and settings are kept. A generator with no robot refuses to
draw rather than guess one.

Every map that comes back has one free region that holds at least nine tenths of the
free space, measured for the robot on the costmap the planner will use. Small closed
pockets may hold the rest, and the printed summary says how many regions there are. A
map that fails is thrown away and another drawn, up to `--attempts`. `--pair` then
picks a start and a goal at random out of the largest region, at least
`--min-distance` apart, so the goal can always be reached from the start; it moves the
first robot to the start and gives it the goal. A world with no robot of its own gets one that can drive, so
the file runs as it is written.

| Option | Meaning |
| --- | --- |
| `--out FILE` | where to write; always required |
| `--size W H` | the world in metres, unless `--from` brings one |
| `--from FILE` | a world to draw into, whose robot the map is drawn for |
| `--seed N` | the seed of the map, and of the world (default 1) |
| `--radius R`, `--margin M` | the robot the map is for, and room beyond it |
| `--pair`, `--min-distance M` | place a start and a goal in the free space |
| `--pair-seed N` | the seed of the start and goal, to move them while the map stays |
| `--resolution R`, `--pieces` | the grid to draw on, and polygons or boxes |
| `--attempts N` | maps to draw before giving up (default 20) |

Each style takes its own settings too: `demuvo generate rooms --help` lists them. The
window draws the same maps from File, New map; see
[the sandbox](docs/sandbox.md#generating-a-map).
The command prints how the map measures and the command line that draws it again.

## The metrics file

`--metrics` writes the run as a CSV file when the window closes; from Python,
`write_metrics(run.metrics("name"))` does the same. The file is UTF-8, with a header
line and one row per robot. Values for the whole run repeat on every row, so files from
many runs, worlds and seeds join into one table. The 26 columns, in order, say who ran
(`robot`, `world`, `seed`), how it went (`time_s`, `steps`, `tasks_done`, `tasks_total`,
`success`, `done_at_s`, `driven_m`, `goal_distance_m`, `goal_angle_rad`, `path_changes`,
`collisions`) and what it ran (`model`, `planner`, `smoother`, `controller`, `replan`,
`estimator`), then `pose_error_m` and four more: `straight_m`, the length of the
straight lines from the start through every goal, which no route beats; `spl`, success
weighted by path length (`straight_m` over the larger of it and `driven_m` for a robot
that did every task, else 0); `stalled_s`, the time it stood still with a task to do;
`min_clearance_m`, the least gap between its body and an obstacle or the border,
read up to 1 m; and `expansions`, the cells or poses its planner looked round, so
planners compare on work done and not on Python's time (empty for a planner with no count). Units are in the names: seconds, metres, radians. `success` and `replan` are 1 or 0, and `path_changes` counts every path the
robot was given, replans included. A value that does not apply is left empty: the goal
error of a robot that finished, `success` and `spl` for a robot with no tasks, `world` for a world
with no file, and the parts of a robot driven from outside demuvo. Without `FILE` the
file is `demuvo_metrics_<world>_<YYYYMMDD-HHMMSS>.csv` in the current directory
(`world` in the name when no file was opened), and a file already there with that name
is replaced.

With `--seeds N`, `--metrics` writes one file for all the seeds, with the same columns and
the same name, and prints its path after the table. It holds every robot of every seed,
seeds in order; the `seed` column tells the runs apart, and `time_s` is each run's own.

## Recording a run

`demuvo trace WORLD --out run.npz` runs a world with no window, to the end of its tasks
or to `--limit` simulated seconds (120 by default), and writes the run to a file: the
world, the pose of every robot at every step, the command it was given and every path
it held. `demuvo replay run.npz` opens the file in the window with a scrubber on the
playback pill, and Left and Right steps back and on. A replay draws the robots, actors
and paths; it holds no lidar scans or local costmaps. From Python, `demuvo.run.trace`
has `record` and `Trace.load`, whose `poses`, `commands` and `paths` are numpy arrays.
The file carries a version number; a map file the world names must still be where it
was when the run was recorded.

## The sandbox

The sandbox is the window `demuvo` opens. It builds, runs, edits, saves and opens worlds.
The scene list and layer switches are on the left, the world with a playback pill is in
the middle, the inspector is on the right, and the log is at the bottom. Every panel
resizes by dragging its edge.

| Tool | Key | Action |
| --- | --- | --- |
| Select | V | click a robot, actor or obstacle to select it; drag it to move it |
| Goal | G | press on the floor, drag to turn the arrow and let go to set the selected robot's goal, as RViz does; Shift adds a waypoint |
| Box, Circle | B, C | drag on the floor |
| Polygon, Line | P, L | click the corners; double click, right click or Enter finishes |
| Add robot, Add actor | Ctrl+N, Ctrl+M | add a robot, add an actor |
| New map | Ctrl+G | choose a generated map from four styles |
| Delete | Delete | delete the selected one |

The inspector shows a form for what is selected: for a robot, its pose, goals, body,
model, planner, smoother, controller, sensors, control period and whether it plans again
while it drives; for an actor, where it starts, its body, whether a robot is pushed out of it
and whether it meets other actors, and its motion; for an obstacle, its pose and size;
for nothing, the world and its costmaps. A field applies as it is left. A name
in the scene list is renamed by a double click or F2. Ctrl+Z and Ctrl+Y undo and redo,
Space plays, S steps and R resets. Warnings from a run go to the log panel. The File menu
saves the world as TOML and opens one. [The sandbox](docs/sandbox.md) documents the whole
window and every key.

## World files

A world is a TOML file: size, seed, obstacles (box, circle, polygon, wall), actors
(moving obstacles the global costmap is not built from), robots and their parts, tasks
(goals and waypoints), sensors, costmaps and, with the `replan` key, when a robot plans
again while it drives. A file is checked when it loads, and a
mistake is named by object and key. [The world file](docs/world-file.md) describes every key.

A Gazebo `.world` or `.sdf` file opens too, seen from above as a robot meets it, with no
robot: add one with the robot tool. Only what lies between 0.1 and 1 m above the floor
counts, so a roof, a ceiling or a floor is not an obstacle. Boxes, cylinders and spheres
become obstacles; a mesh (`.dae`, `.stl` or `.obj`) is cut at the same heights, and each
region of the cut becomes one box, turned if it needs to be, or one polygon. A model the
file includes is read too, from the folders Gazebo searches (set `GZ_SIM_RESOURCE_PATH`
for yours) and from the Fuel cache. Anything that cannot be read, such as a mesh that
is missing, gives a warning that names it. `examples/gazebo/` holds the TurtleBot3
world that Nav2 uses, with its meshes, and two supermarket and cafe worlds whose meshes
are not shipped, so they warn. `demuvo examples/gazebo/turtlebot3_world.sdf` opens the
first.

![A walker crosses the corridor and a cart does a lap round the box. The robot's first
path runs straight through them; its lidar finds the walker and A* takes it round.](docs/actors.gif)

## Python

`Run` steps a world with no window, and the functions in `demuvo.edit` build and change a
world. Each returns a new world.

```python
from demuvo import Run, edit

world = edit.new_world()  # 10 by 6 m, one robot, r1
world = edit.set_goal(world, "r1", (8.0, 1.0, 0.0))
run = Run(world)
run.until_done(60.0)
print("\n".join(run.result()))
```

[Python](docs/python.md) lists the edit functions and the `Run` methods.

## Running many seeds

`--seeds N` runs the world's seed and the `N - 1` after it, each to the end or to
`--limit` simulated seconds, with no window. `--jobs J` runs `J` at once; the rows are the
same for any `J`.

```bash
demuvo examples/worlds/demo.toml --seeds 4 --jobs 4
```

```text
seed  done  time (s)  collisions
   7   yes     19.26           0
   8   yes     19.26           0
   9   yes     19.26           0
  10   yes     19.26           0
4 of 4 runs done
```

The demo world has no noise, so the rows match. A world with encoder or lidar noise gives
rows that differ, and the same seed always gives the same row. Add `--metrics` to also
write every seed to one CSV file; see [the metrics file](#the-metrics-file).

## Adding a planner, smoother or controller

A planner, a smoother and a controller are classes, named as `module:Class` in a robot of
the world file. demuvo builds the class and runs it beside the built-in ones.

```toml
[[robot]]
name = "r1"
model = "diff_drive"
shape = { name = "circle", radius = 0.2 }
pose = [1.0, 1.0, 0.0]
planner = "breadth_first:BreadthFirst"
controller = "turn_then_drive:TurnThenDrive"
controller_params = { speed = 0.6 }
```

| Kind | Methods |
| --- | --- |
| Planner | `configure(costmap)`; `plan(start, goal)` returns an array of x, y, angle, or an empty array |
| Smoother | `configure(costmap)`; `smooth(path)` returns a path |
| Controller | `command(obs)` returns a `Twist` |

The module must be importable. `examples/plugins` holds a breadth-first planner and a
turn-then-drive controller, and `examples/worlds/plugins.toml` races them against A* and
pure pursuit:

```bash
PYTHONPATH=examples/plugins demuvo examples/worlds/plugins.toml
```

![Two robots race along two lanes. r1 uses a planner and a controller from
examples/plugins; r2 uses A* and pure pursuit.](docs/plugins.gif)

[Your own algorithms](docs/plugins.md) documents what each class receives and returns, and
how a class is listed in the window.

## What is inside

- **A window** to build a world, run it, undo, rename, save and open. It is drawn by
  demuvo on numpy and shown through the system's GLFW and OpenGL, so it needs no Python
  package for the window.
- **A flat 2D world** with no physics engine: obstacles (box, circle, polygon, wall), solid
  to robots, and maps read from a `map.yaml`.
- **Robots** with a differential-drive model, a car-like (Ackermann) model and a mecanum
  model that also moves sideways, all driven by a ROS-style `Twist`, wheel encoders with
  noise, and a dead-reckoning estimator. A controller is told what its robot can do, so a
  car is driven within its steering and a mecanum robot moves sideways.
- **Sensing:** any number of lidars on a robot, each with its mount, noise and scan rate,
  and a local costmap that the robot builds from their scans.
- **Planning and control:** `StraightLine`, `AStar`, `Dijkstra` and `ThetaStar` planners and a
  `LineOfSight` smoother on a global costmap, `Dubins`, `ReedsShepp` and `HybridAStar` planners for a car (the last plans round obstacles on the costmap), a `PurePursuit`
  controller that can reverse, a `Stanley` controller, a `DWB` controller, a local planner that steers round
  what the lidar sees in the local costmap and slides a mecanum robot sideways round it,
  and an `OmniPursuit` controller that moves a mecanum robot straight along its path
  while it turns to the goal's angle. A robot can plan again
  while it drives, on the global costmap with the local one laid over it, when its path
  is blocked, it is off the path, it is stuck, or a timer runs out.
- **Exact time:** a step length and a controller rate that you set apart, and results that
  repeat to the last bit on one machine.
- **Scripting:** a `Run` to step a world from a script or a benchmark, edit functions that
  build and save a world, and a recorder that writes GIFs of any world with no window.

## To do

The full list, with sizes and what the first release still needs, is in the
[roadmap](docs/roadmap.md). Next:

- [ ] A recorder and a replay, so a run can be saved, played back and compared.
- [ ] A benchmark runner over planners, controllers, models, worlds and seeds, in one table.
- [ ] Skid-steer and forklift models.
- [ ] A parking controller for the car, and a fix for the car in tight rooms.
- [ ] An extended Kalman filter, SLAM and more sensors, written from scratch.
- [ ] Swarms, ROS 2 bridge, a Debian package and a faster core in C++ and Rust.

## Documentation

| Page | Contents |
| --- | --- |
| [The sandbox](docs/sandbox.md) | the window: tools, forms, files, undo, the log, all the keys |
| [Your own algorithms](docs/plugins.md) | write a planner, a smoother or a controller |
| [The world file](docs/world-file.md) | every key: obstacles, robots, tasks, costmaps, lidar, time |
| [A planner in C++ or Rust](docs/native.md) | write the search as one C function and call it from a world file |
| [Benchmarks](docs/benchmarks.md) | compare planners and controllers over worlds and seeds from one file |
| [Python](docs/python.md) | `Run`, the edit functions, seeds, what stays exact |
| [Roadmap](docs/roadmap.md) | what is built, what the first release needs, and the longer list |

## Develop

```bash
git clone https://github.com/dcapacho3/demuvo.git
cd demuvo
pip install -e . --group dev     # needs pip 25.1 or later
pre-commit install
python -m pytest
pylint src tests
```

The window tests need `libglfw3`, `libgl1` and `xvfb`, and the tests of the
[C++ and Rust planner](docs/native.md) need `g++` and `cargo`; each is skipped where its
tool is missing.

Each part of the code is a folder under `src/demuvo/` (`world`, `models`, `costmap`,
`sim`, `actors`, `sensing`, `planners`, `smoothers`, `controllers`, `nav`, `evaluation`, `run`,
`gui`), plus the files `options.py`, `edit.py`, `runner.py`, `paths.py`, `plugins.py` and
`verify.py`, and its tests sit in a `tests` folder inside it.

Pose maths comes from [robomath](https://github.com/dcapacho3/robomath).

## License

Apache 2.0. Copyright 2026 David Capacho. See [LICENSE](LICENSE).
