// Breadth-first search on the costmap, in C++. It finds the path with the fewest
// steps, in four directions, over cells that cost no more than AVOID.
//
// Build:  g++ -O2 -shared -fPIC -o libbfs.so bfs.cpp
// Use:    planner = "demuvo.planners:Native"
//         planner_params = { library = "examples/native/libbfs.so" }

#include <queue>
#include <utility>
#include <vector>

extern "C" int plan(const unsigned char *costs, int rows, int cols,
                    int start_row, int start_col, int goal_row, int goal_col,
                    int *out, int max_cells) {
    const int AVOID = 120;
    const int steps[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    auto blocked = [&](int r, int c) { return costs[r * cols + c] > AVOID; };
    if (blocked(start_row, start_col) || blocked(goal_row, goal_col)) return 0;

    std::vector<int> came_from(rows * cols, -2);  // -2: not seen, -1: the start
    std::queue<int> queue;
    came_from[start_row * cols + start_col] = -1;
    queue.push(start_row * cols + start_col);
    const int goal = goal_row * cols + goal_col;
    while (!queue.empty() && came_from[goal] == -2) {
        int cell = queue.front();
        queue.pop();
        for (auto &step : steps) {
            int r = cell / cols + step[0], c = cell % cols + step[1];
            if (r < 0 || r >= rows || c < 0 || c >= cols) continue;
            if (came_from[r * cols + c] != -2 || blocked(r, c)) continue;
            came_from[r * cols + c] = cell;
            queue.push(r * cols + c);
        }
    }
    if (came_from[goal] == -2) return 0;

    std::vector<int> path;  // from the goal back to the start
    for (int cell = goal; cell != -1; cell = came_from[cell]) path.push_back(cell);
    int count = static_cast<int>(path.size());
    if (count > max_cells) return 0;
    for (int i = 0; i < count; ++i) {
        int cell = path[count - 1 - i];
        out[2 * i] = cell / cols;
        out[2 * i + 1] = cell % cols;
    }
    return count;
}
