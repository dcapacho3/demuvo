# Your own algorithms

A planner, a smoother and a controller are each a class that you name in the world file.
demuvo builds it, gives it what it needs, and runs it next to the built-in ones, in the
same world and with the same seed. That makes a small, fair place to try an idea.

![Two robots race along two lanes. r1 uses the planner and controller in
examples/plugins; r2 uses A* and pure pursuit.](plugins.gif)

```bash
PYTHONPATH=examples/plugins demuvo examples/worlds/plugins.toml
```

`PYTHONPATH` puts the folder with your files where Python looks for modules; `--check`
needs it too, since checking a file loads the classes it names. The window
opens the race; press Space. With the numbers from this world, r1 reaches its goal at
18.86 s after 9.00 m and r2 at 16.01 s after 8.62 m, with no collision.

## Start from a file that runs

`demuvo new planner my_planner` writes `my_planner.py` with a planner that already works
(a straight line), and says what to write in the world file. `smoother` and `controller`
do the same for the other two. Change one thing at a time.

## The three kinds

You write a class and name it as `module:Class`:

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

A setting in `planner_params`, `smoother_params` or `controller_params` is passed to the
class as a keyword argument. A class with number or true/false arguments that have a
default also appears, with a field for each, in the inspector of the window.

**A planner** has two methods.

- `configure(costmap)` is called before the first plan with the robot's global costmap
  (`None` if the world turns it off), and again with a new costmap whenever the map the
  robot plans on changes: a robot with `replan` lays its local costmap over the global
  one before each plan. Keep the latest, and make again anything you derived from the
  one before.
- `plan(start, goal)` returns the path as an array of shape (N, 3), rows of x, y, angle,
  or an array of shape (0, 3) if there is none. `start` and `goal` are poses with
  `.xyt` and `.translation`.

**A smoother** has `configure(costmap)`, called as a planner's is, and `smooth(path)`,
which returns a better path of the same shape.

**A controller** has `command(obs)` and returns a `Twist`. It runs every `control_period`
seconds, and its last command stays in force between runs. It sees only the observation:
`obs.pose`, `obs.path`, `obs.goal`, `obs.goal_tolerance`, `obs.dt`, `obs.scans` (the
latest scan of each lidar), `obs.costmap` (the local costmap), `obs.path_changes`
(a count that grows when the path is replaced, by a new task, `set_path` or a
[replan](world-file.md#replanning), so a controller that keeps state knows to start
over) and `obs.limits` (what commands the robot's model can follow: `max_v`,
`max_w(vx)`, `turns_in_place`, and `max_vy` with `strafes` for sideways speed; an
`ackermann` robot's turn rate is bounded in proportion to its speed, so a controller that
ignores the limits may command a turn the robot cannot make, and only a `mecanum` robot
has a `max_vy` above 0, so only it follows a `vy`). It does not see the simulation.

**A motion** moves an [actor](world-file.md#actors), not a robot, and is named as
`motion = "module:Class"` with `motion_params`. It has `configure(start, rng)`, called once
with the actor's start pose and a random stream of its own, and `pose_at(time)`, which
returns the actor's pose at a simulated time. The pose must depend on the time alone, so
draw any random number in `configure` and keep it; that is what makes a run repeat.
`demuvo.actors:Waypoints` is the one that comes with demuvo.

A planner that finds no way returns an empty path. The robot then stays still, and the log
says so.

## A planner in thirty lines

`examples/plugins/breadth_first.py` is breadth-first search on the costmap. It visits the
cells in rings round the start until it reaches the goal. It moves in four directions, so
its paths have square corners. Read it, then change one line.

```python
class BreadthFirst:
    def configure(self, costmap):
        self.costmap = costmap

    def plan(self, start, goal):
        ...  # breadth-first search over cells that are not avoided
        return with_headings(points, goal.xyt[2])
```

Things to try:

- Lower `AVOID` and the path keeps farther from the walls. Raise it toward 252 and it
  hugs them.
- Add `smoother = "demuvo.smoothers.line_of_sight:LineOfSight"` to r1 and watch the
  corners go.
- Change `STEPS` to eight directions. What changes in the path? In the time?
- Make it A*: keep a priority queue and order it by cost so far plus the distance left.

## A controller in thirty lines

`examples/plugins/turn_then_drive.py` turns on the spot until it faces a point of the
path a little way ahead, then drives and steers a little. It is simpler than `PurePursuit`
and loses time turning. Change `speed`, `ahead`, `turn_rate` and `face_within` in
`controller_params` and watch it.

## A planner in C++ or Rust

A planner can also be one function in a shared library, with no Python written. See
[A planner in C++ or Rust](native.md).

## Keep a run exact

A run repeats only if your code does. Do not use the clock, and do not use `random`
without a seed. If your algorithm needs chance, take a `seed` in `planner_params` or
`controller_params` and make a generator from it.

## Show a class in the window's lists

The planner, smoother and controller lists of the inspector hold the built-in classes and
any that a package names in its entry points:

```toml
[project.entry-points."demuvo.planners"]
breadth_first = "mypackage.planners:BreadthFirst"
```

The groups are `demuvo.planners`, `demuvo.smoothers` and `demuvo.controllers`. Only the
`module:Class` text is read at start; the class is loaded when a robot uses it.

A form leaves out a setting that does nothing for the selected robot when the class
names it in a tuple class attribute: `car_only` for a setting only a robot that cannot
turn in place uses, `spot_only` for one only a robot that can turn in place uses, and
`strafe_only` for one only a robot that moves sideways uses. `DWB` lists its sideways
speeds in `strafe_only`, so they show for a `mecanum` robot alone:

```python
class MyController:
    strafe_only = ("max_vel_y",)
```

## From Python

`Run` takes a world file or a `World` and needs the same `PYTHONPATH`. `Navigation` also
takes a goal or a path from outside with `set_goal` and `set_path`, for a program that
plans somewhere else; the planner and smoother then stay out of it.
