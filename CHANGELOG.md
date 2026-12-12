# Changelog

## 0.1.0

**Compare and repeat**

- `demuvo bench FILE` runs every pairing of planner, smoother, controller and model
  over worlds and seeds from one TOML file, and prints one table and writes one CSV.
- `demuvo --verify-determinism` runs a world twice and names the first step at which a
  pose differs.
- The metrics file has five more columns: `straight_m`, `spl`, `stalled_s`,
  `min_clearance_m` and `expansions`.

**Record and replay**

- `demuvo trace` writes a run to a versioned file; `demuvo replay` plays it in the
  window with a scrubber, and Left and Right step back and on.

**Algorithms**

- New planners: `Dijkstra` and `ThetaStar`. `AStar` takes a `heuristic_weight` and
  counts its `expansions`; `HybridAStar` counts its expansions too.
- New controller: `Stanley`.

**Your own algorithms**

- `Native` calls one C++ or Rust function as a planner, with breadth-first examples in
  both (`docs/native.md`).
- `demuvo new planner|smoother|controller NAME` writes a starter file that runs.

**Install**

- Debian packages for demuvo and robomath, built by `packaging/build-deb.sh` and tested by
  `packaging/test-deb.sh` on Debian 13 and Ubuntu 24.04. `docs/packaging.md` explains each file.

**Checks**

- Pylint runs in CI, beside ruff and the tests at 100% coverage.

## 0.0.1

The first upload: a 2D world with differential, car and mecanum models, lidar, a
costmap, A*, Dubins, Reeds-Shepp and Hybrid A* planners, pure pursuit, DWB and omni
pursuit controllers, replanning, a window, and world generators.
