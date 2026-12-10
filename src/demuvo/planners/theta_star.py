"""The Theta* planner - A* whose paths turn at any angle, not only by 45 degrees."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np
from robomath import Transform2D

from ..paths import along_path, with_headings
from .astar import _STEPS_8, AStar, _trace


@dataclass
class ThetaStar(AStar):
    """A search over the cells of the costmap that shortcuts through the parent.

    It runs as `AStar` does, with one change. When it looks at a neighbour of a
    cell, it asks whether the cell's own parent can see the neighbour along a
    straight line over free cells. If so, the neighbour takes the parent, and the
    path skips the cell between them. The result turns at any angle and is
    shorter than the path of `AStar`, which the grid bends, and it needs no
    smoother. The price is a straight-line check for each neighbour, so a
    search costs more time per cell it opens.

    A step costs its length times the mean of `1 + cost_weight * cost /
    MAX_NON_OBSTACLE` over the cells it enters, and a line is clear when every
    cell it crosses is free, as for `AStar`. The path is given at one point for
    each cell width, as `AStar`'s is. The settings are those of `AStar`, except
    that the search always moves to the eight neighbours.

    Attributes:
        connectivity: fixed at 8.
    """

    connectivity: int = field(default=8, init=False)

    def plan(self, start: Transform2D, goal: Transform2D) -> np.ndarray:
        """The path from start to goal, shape (N, 3); shape (0, 3) if there is none."""
        path = super().plan(start, goal)
        if len(path) < 2:
            return path
        dense = along_path(path, self._costmap.resolution)
        return with_headings(dense, goal.xyt[2])

    def _search(self, blocked, price, first, last):  # pylint: disable=too-many-locals
        """The cells where the path turns, from first to last, or None if none.

        The cells between two of them are crossed by the straight line that
        joins them.
        """
        rows, cols = blocked.shape
        shut, cost_of = blocked.ravel().tolist(), price.ravel().tolist()
        resolution = self._costmap.resolution
        weight = resolution * self.heuristic_weight
        goal = last[0] * cols + last[1]
        start = first[0] * cols + first[1]
        best = [math.inf] * (rows * cols)
        came_from = [-1] * (rows * cols)
        best[start] = 0.0
        h0 = weight * math.hypot(first[0] - last[0], first[1] - last[1])
        queue = [(h0, h0, 0, start)]
        found, popped = 1, 0
        while queue:
            estimate, remaining, _, cell = heapq.heappop(queue)
            if estimate - remaining > best[cell] + 1e-9:
                continue  # a cheaper way to this cell was found after this entry
            popped += 1
            if cell == goal:
                break
            row, col = divmod(cell, cols)
            # The parent first, since a line from it skips this cell.
            parent = came_from[cell] if came_from[cell] != -1 else cell
            for dr, dc in _STEPS_8:
                r, c = row + dr, col + dc
                if not (0 <= r < rows and 0 <= c < cols) or shut[r * cols + c]:
                    continue
                ahead = r * cols + c
                for origin in dict.fromkeys((parent, cell)):
                    if origin == ahead:  # the parent is the neighbour: no line
                        continue
                    cost = _line_price(origin, ahead, cols, shut, cost_of)
                    if cost is not None:
                        break
                else:
                    continue
                cost *= resolution
                total = best[origin] + cost
                if total < best[ahead]:
                    best[ahead] = total
                    came_from[ahead] = origin
                    h = weight * math.hypot(r - last[0], c - last[1])
                    heapq.heappush(queue, (total + h, h, found, ahead))
                    found += 1
        self.expansions += popped
        return _trace(came_from, goal, cols) if best[goal] < math.inf else None


def _line_price(a, b, cols, shut, cost_of) -> float | None:
    """The price of the straight line between two cells, in cell widths, or None.

    The line is clear when every cell it touches, but the first, is free; a line
    through the corner where two cells meet touches both of the others too, so it
    cannot squeeze between two blocked cells. Its price is its length times the
    mean price of the cells it touches.
    """
    row, col = divmod(a, cols)
    row_end, col_end = divmod(b, cols)
    dx, dy = abs(col_end - col), abs(row_end - row)
    step_x, step_y = (1 if col_end > col else -1), (1 if row_end > row else -1)
    error = dx - dy
    total = count = 0
    left = 1 + dx + dy  # cells to visit; a step through a corner makes two at once
    while True:
        left -= 1
        cell = row * cols + col
        if cell != a:
            if shut[cell]:
                return None
            total, count = total + cost_of[cell], count + 1
        if left == 0:
            break
        if error > 0:
            col, error = col + step_x, error - 2 * dy
        elif error < 0:
            row, error = row + step_y, error + 2 * dx
        else:  # exactly through a corner: the two cells that meet there count too
            for side in (row * cols + col + step_x, (row + step_y) * cols + col):
                if shut[side]:
                    return None
                total, count = total + cost_of[side], count + 1
            row, col, error = row + step_y, col + step_x, error + 2 * (dx - dy)
            left -= 1
    return math.hypot(dx, dy) * total / count
