# Benchmarks

`demuvo bench` runs every combination of planners, controllers and models you list, on
every world you list, under several seeds, and prints one table. It opens no window.

```bash
demuvo bench examples/benchmarks/planners.toml --jobs 4
```

```text
world  config                 done  time (s)  driven (m)   spl  collisions  expansions
astar  AStar/PurePursuit       6/6     12.34        8.52  0.94           0        4238
astar  AStar/Stanley           6/6     12.56        8.64  0.93           0        4238
astar  Dijkstra/PurePursuit    6/6     13.21        8.74  0.92           0       17366
astar  Dijkstra/Stanley        6/6     13.26        8.81  0.91           0       17366
astar  ThetaStar/PurePursuit   6/6     12.06        8.26  0.97           0        5951
astar  ThetaStar/Stanley       6/6     12.06        8.26  0.97           0        5951
```

`done` counts the robots that did every task, `time` is their mean time, `spl` is the
mean [success weighted by path length](../README.md#the-metrics-file) and `expansions`
is the mean work of the planner. A world with several robots gives one run for each
robot.

## The file

```toml
version = 1

[benchmark]
worlds = ["../worlds/astar.toml"]   # relative to this file
seeds = 3                           # the world's own seed, and the ones after it
limit = 60.0                        # simulated seconds before a run stops
jobs = 4                            # runs at once; --jobs replaces it
csv = "planners.csv"                # every metrics row; --csv replaces it

[grid]
planner = ["demuvo.planners:AStar", "demuvo.planners:ThetaStar"]
controller = [
  { class = "demuvo.controllers:PurePursuit", params = { speed = 0.8 }, name = "pp" },
  "demuvo.controllers:Stanley",
]
```

Only `worlds` is needed. The `[grid]` table may hold `planner`, `smoother`,
`controller` and `model`, each a list of choices. A choice is a class as
`"module:Class"` (a model's name for `model`), or a table with `class`, `params` (its
settings) and `name` (its label in the results; the class name by default). The smoother
`"none"` means no smoother, so a grid can compare with and without one.

Every combination of the lists runs on every world. A part you leave out stays as the
world file has it. A choice is set on every robot that demuvo drives, and a robot with
no controller, driven from outside, is left alone. Your own classes work as in a world
file: put their folder on `PYTHONPATH`.

## What comes out

Runs repeat exactly, and the rows come in the same order whatever `--jobs` is. The CSV
file has the [metrics columns](../README.md#the-metrics-file) with a `config` column in
front, one row for each robot and seed, so a spreadsheet or pandas groups it any way
you like.
