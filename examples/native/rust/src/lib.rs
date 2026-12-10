// Breadth-first search on the costmap, in Rust. It finds the path with the fewest
// steps, in four directions, over cells that cost no more than AVOID.
//
// Build:  cargo build --release          (in this folder)
// Use:    planner = "demuvo.planners:Native"
//         planner_params = { library = "examples/native/rust/target/release/libbfs.so" }

use std::collections::VecDeque;

const AVOID: u8 = 120;
const STEPS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

/// # Safety
/// `costs` holds `rows * cols` bytes and `out` has room for `2 * max_cells` ints.
#[no_mangle]
pub unsafe extern "C" fn plan(
    costs: *const u8,
    rows: i32,
    cols: i32,
    start_row: i32,
    start_col: i32,
    goal_row: i32,
    goal_col: i32,
    out: *mut i32,
    max_cells: i32,
) -> i32 {
    let costs = std::slice::from_raw_parts(costs, (rows * cols) as usize);
    let blocked = |r: i32, c: i32| costs[(r * cols + c) as usize] > AVOID;
    if blocked(start_row, start_col) || blocked(goal_row, goal_col) {
        return 0;
    }
    // -2: not seen, -1: the start, else the cell it was reached from.
    let mut came_from = vec![-2i32; (rows * cols) as usize];
    let start = start_row * cols + start_col;
    let goal = goal_row * cols + goal_col;
    came_from[start as usize] = -1;
    let mut queue = VecDeque::from([start]);
    while let Some(cell) = queue.pop_front() {
        if came_from[goal as usize] != -2 {
            break;
        }
        for (dr, dc) in STEPS {
            let (r, c) = (cell / cols + dr, cell % cols + dc);
            if r < 0 || r >= rows || c < 0 || c >= cols {
                continue;
            }
            if came_from[(r * cols + c) as usize] != -2 || blocked(r, c) {
                continue;
            }
            came_from[(r * cols + c) as usize] = cell;
            queue.push_back(r * cols + c);
        }
    }
    if came_from[goal as usize] == -2 {
        return 0;
    }
    let mut path = vec![];
    let mut cell = goal;
    while cell != -1 {
        path.push(cell);
        cell = came_from[cell as usize];
    }
    path.reverse();
    if path.len() as i32 > max_cells {
        return 0;
    }
    let out = std::slice::from_raw_parts_mut(out, 2 * path.len());
    for (i, cell) in path.iter().enumerate() {
        out[2 * i] = cell / cols;
        out[2 * i + 1] = cell % cols;
    }
    path.len() as i32
}
