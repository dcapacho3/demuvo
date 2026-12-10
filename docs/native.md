# A planner in C++ or Rust

A planner can be one function in a shared library. demuvo calls it through the `Native`
planner, so you write the search and nothing else: no Python, no binding library, no
extra install beyond your compiler.

## The function

```c
int plan(const unsigned char *costs, int rows, int cols,
         int start_row, int start_col, int goal_row, int goal_col,
         int *out, int max_cells);
```

- `costs` is the costmap, row after row, one byte a cell. Row 0 is the lowest y. A cost
  of 253 or more is blocked; lower costs rise toward the walls.
- Write the cells of the path into `out`, from the start cell to the goal cell, as a
  row then a column for each, and return how many cells you wrote.
- Return 0 if there is no path.

demuvo turns the cells into the path: the middle of each cell, the exact start and goal
at the ends, and a heading along each step. It stops with a message if the cells do not
run from the start cell to the goal cell.

## C++

`examples/native/bfs.cpp` is breadth-first search in 50 lines.

```bash
g++ -O2 -shared -fPIC -o examples/native/libbfs.so examples/native/bfs.cpp
```

## Rust

`examples/native/rust` is the same search in Rust, a crate with `crate-type = ["cdylib"]`
and one function marked `#[no_mangle] pub unsafe extern "C"`.

```bash
cd examples/native/rust && cargo build --release
```

## Use it

```toml
[[robot]]
planner = "demuvo.planners:Native"
planner_params = { library = "examples/native/libbfs.so" }
```

For the Rust build the library is `examples/native/rust/target/release/libbfs.so`. A
relative name is taken from the folder you run demuvo in. `function` names the function
if it is not `plan`, and `max_cells` is the room `out` has (100000 cells by default).

Both examples give the same path as the Python planner in
[examples/plugins](../examples/plugins/breadth_first.py), cell for cell. Change the
`AVOID` cost, or turn the queue into a priority queue and make it A*, and compare the
two with [`demuvo bench`](benchmarks.md).

The library holds no state between calls and must not read the clock or a random
number it did not seed, so a run still repeats exactly. A planner that needs the
robot's pose or angle, or a controller written this way, is not covered: use the
[Python class](plugins.md), which may call your library itself.
