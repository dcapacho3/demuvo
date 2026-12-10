"""A planner written in C, C++ or Rust, in a shared library, called through ctypes."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass, field

import numpy as np
from robomath import Transform2D

from ..costmap import Costmap
from ..paths import with_headings
from ..plugins import check_positive
from .base import no_path


@dataclass
class Native:
    """Plans with a function in a shared library, so a planner needs no Python.

    The function has this C signature, which C, C++ and Rust all can write. The
    costs are those of the costmap, row after row, one byte a cell, row 0 at the
    lowest y; a cell of 253 or more is blocked. The function writes the cells of
    the path, from the start cell to the goal cell, as pairs of row and column
    into `out`, and returns how many cells it wrote, or 0 if there is no path.

        int plan(const unsigned char *costs, int rows, int cols,
                 int start_row, int start_col, int goal_row, int goal_col,
                 int *out, int max_cells);

    demuvo turns the cells into a path: the middle of each cell, the exact start
    and goal at the ends, and a heading along each step. `examples/native` has a
    breadth-first search in C++ and in Rust, and `docs/native.md` how to build them.

    Attributes:
        library: the file of the shared library, such as `libbfs.so`; a relative
            name is taken from the folder demuvo runs in.
        function: the name of the function in it.
        max_cells: the room the function has for cells; a path longer than this
            is an error.
    """

    library: str
    function: str = "plan"
    max_cells: int = 100_000
    _plan: object = field(default=None, init=False, repr=False, compare=False)
    _costmap: Costmap | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Open the library and find the function, so a wrong name fails early."""
        check_positive(self, "max_cells")
        try:
            lib = ctypes.CDLL(os.path.abspath(self.library))
        except OSError as error:
            raise ValueError(f"cannot open the library: {error}") from error
        self._plan = getattr(lib, self.function)
        self._plan.restype = ctypes.c_int
        pointer, number = ctypes.c_void_p, ctypes.c_int
        self._plan.argtypes = [pointer, *[number] * 6, pointer, number]

    def configure(self, costmap: Costmap | None) -> None:
        """Take the costmap to search.

        Raises:
            ValueError: if there is none, since this planner cannot work without.
        """
        if costmap is None:
            raise ValueError("Native needs a costmap, but the world turns it off")
        self._costmap = costmap

    def plan(self, start: Transform2D, goal: Transform2D) -> np.ndarray:
        """The path from start to goal, shape (N, 3); shape (0, 3) if there is none.

        Raises:
            ValueError: if the function reports a count that makes no sense, or a
                path that does not run from the start cell to the goal cell.
        """
        if self._costmap is None:
            raise ValueError("Native is not configured; call configure first")
        costmap = self._costmap
        for name, pose in (("start", start), ("goal", goal)):
            if not costmap.in_bounds(*pose.xyt[:2]):
                return no_path(
                    "Native", "the %s (%.2f, %.2f) is off the map", name, *pose.xyt[:2]
                )
        first = costmap.world_to_cell(*start.xyt[:2])
        last = costmap.world_to_cell(*goal.xyt[:2])
        costs = np.ascontiguousarray(costmap.data, dtype=np.uint8)
        out = np.zeros((self.max_cells, 2), dtype=np.int32)
        count = self._plan(
            costs.ctypes.data,
            *costs.shape,
            *first,
            *last,
            out.ctypes.data,
            self.max_cells,
        )
        if count == 0:
            return no_path(
                "Native",
                "the function found no path from cell %s to cell %s",
                first,
                last,
            )
        cells = out[:count]
        if not 0 < count <= self.max_cells or (
            (cells[0] != first).any() or (cells[-1] != last).any()
        ):
            raise ValueError(
                f"the function gave {count} cells that do not run from the start "
                f"cell {first} to the goal cell {last}, in a room of {self.max_cells}"
            )
        middle = [costmap.cell_to_world(r, c) for r, c in cells[1:-1].tolist()]
        points = np.array([start.xyt[:2], *middle, goal.xyt[:2]])
        return with_headings(points, goal.xyt[2])
