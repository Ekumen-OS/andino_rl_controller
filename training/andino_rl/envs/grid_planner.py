# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Occupancy-grid A* planning that returns NavFn-like raw cell-center paths."""

import heapq
import math

import numpy as np
from numba import njit
from scipy.ndimage import distance_transform_edt

from .costmap import INSCRIBED, LETHAL, RESOLUTION, nav2_inflation_cost

# Absorbs float error when a box edge falls exactly on a cell boundary.
_EDGE_EPS = 1e-6

# Normalized cost at or above which a cell is impassable (Nav2 inscribed or lethal).
BLOCKED_COST = (INSCRIBED - 0.5) / LETHAL
# Extra traversal cost per metre at full normalized cost.
CELL_COST_WEIGHT = 5.0

_NEIGHBORS = ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))
_SQRT2 = math.sqrt(2)


def _compile(signature: str):
    """``njit`` with an on-disk cache, or without one where the cache is unusable."""

    def decorate(func):
        try:
            return njit(signature, cache=True)(func)
        except Exception:
            # No writable directory, a full disk or a damaged cache file must not break the import.
            # A genuine compile error is raised again here.
            return njit(signature)(func)

    return decorate


@_compile("float64(int64, int64, int64, int64)")
def _octile(r0, c0, r1, c1):
    """Octile distance in cells."""
    dx, dy = abs(r0 - r1), abs(c0 - c1)
    return (dx + dy) + (_SQRT2 - 2) * min(dx, dy)


# The explicit signature compiles at import, so the training process fills the on-disk cache
# before its env workers start.
@_compile("Tuple((int64[::1], float64))(boolean[:, ::1], float64[:, ::1], int64, int64, float64)")
def _a_star(blocked, weight, start, goal, resolution):
    """A* over flat ``row * cols + col`` cell indices; returns (goal-to-start cells, cost)."""
    rows, cols = blocked.shape
    goal_r, goal_c = goal // cols, goal % cols
    diag = _SQRT2 * resolution

    came_from = np.full(rows * cols, -1, dtype=np.int64)
    gscore = np.full(rows * cols, np.inf)
    closed = np.zeros(rows * cols, dtype=np.bool_)
    gscore[start] = 0.0
    oheap = [(_octile(start // cols, start % cols, goal_r, goal_c) * resolution, start)]

    while oheap:
        current = heapq.heappop(oheap)[1]
        if closed[current]:
            continue
        if current == goal:
            cells = [current]
            while came_from[current] >= 0:
                current = came_from[current]
                cells.append(current)
            return np.array(cells), gscore[goal]

        closed[current] = True
        for i, j in _NEIGHBORS:
            r, c = current // cols + i, current % cols + j
            if not (0 <= r < rows and 0 <= c < cols) or blocked[r, c]:
                continue
            neighbor = r * cols + c
            if closed[neighbor]:
                continue
            step = diag if i != 0 and j != 0 else resolution
            tentative = gscore[current] + step * weight[r, c]
            if tentative < gscore[neighbor]:
                came_from[neighbor] = current
                gscore[neighbor] = tentative
                priority = tentative + _octile(r, c, goal_r, goal_c) * resolution
                heapq.heappush(oheap, (priority, neighbor))

    return np.empty(0, dtype=np.int64), np.inf


def a_star(
    grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int], resolution: float
) -> tuple[list[tuple[int, int]], float]:
    """A* over (row, col) cells of a normalized-cost grid; returns (cells, cost in metres).

    Each step costs its length times ``1 + CELL_COST_WEIGHT * cost`` of the cell entered. Cells
    at ``BLOCKED_COST`` or above are never entered; the start cell is allowed whatever its cost.
    Returns ``([], inf)`` when the goal is unreachable.
    """
    cols = grid.shape[1]
    blocked = np.ascontiguousarray(grid >= BLOCKED_COST)
    weight = np.ascontiguousarray(1.0 + CELL_COST_WEIGHT * grid.astype(np.float64))
    cells, cost = _a_star(
        blocked, weight, start[0] * cols + start[1], goal[0] * cols + goal[1], resolution
    )
    return [divmod(cell, cols) for cell in cells[::-1].tolist()], cost


class GridPlanner:
    """Center-origin grid holding normalized Nav2 costs (``cost / 254``); plans A* paths."""

    def __init__(self, width: float = 10.0, height: float = 10.0, resolution: float = RESOLUTION):
        self.width = width
        self.height = height
        self.resolution = resolution
        self.cols = round(width / resolution)
        self.rows = round(height / resolution)
        self.grid = np.zeros((self.rows, self.cols), dtype=np.float32)

        self.origin_x = width / 2.0
        self.origin_y = height / 2.0

    def reset_grid(self):
        """Clear the grid back to all-free."""
        self.grid.fill(0.0)

    def _cell_coord(self, v: float | np.ndarray, origin: float) -> float | np.ndarray:
        return (v + origin) / self.resolution

    def add_obstacle(self, x: float, y: float, radius: float):
        """Mark lethal every cell whose center lies within ``radius`` of (x, y)."""
        c0 = max(0, int(np.floor(self._cell_coord(x - radius, self.origin_x))))
        c1 = min(self.cols - 1, int(np.floor(self._cell_coord(x + radius, self.origin_x))))
        r0 = max(0, int(np.floor(self._cell_coord(y - radius, self.origin_y))))
        r1 = min(self.rows - 1, int(np.floor(self._cell_coord(y + radius, self.origin_y))))
        if c0 > c1 or r0 > r1:
            return
        cx = (np.arange(c0, c1 + 1) + 0.5) * self.resolution - self.origin_x
        cy = (np.arange(r0, r1 + 1) + 0.5) * self.resolution - self.origin_y
        inside = (cy[:, None] - y) ** 2 + (cx[None, :] - x) ** 2 <= radius * radius
        self.grid[r0 : r1 + 1, c0 : c1 + 1][inside] = 1.0

    def add_box_obstacle(self, x: float, y: float, size_x: float, size_y: float):
        """Mark lethal every cell overlapping the box (half-extents size_x, size_y)."""
        c0 = int(np.floor(self._cell_coord(x - size_x, self.origin_x) + _EDGE_EPS))
        c1 = int(np.ceil(self._cell_coord(x + size_x, self.origin_x) - _EDGE_EPS)) - 1
        r0 = int(np.floor(self._cell_coord(y - size_y, self.origin_y) + _EDGE_EPS))
        r1 = int(np.ceil(self._cell_coord(y + size_y, self.origin_y) - _EDGE_EPS)) - 1
        c0, r0 = max(0, c0), max(0, r0)
        c1, r1 = min(self.cols - 1, c1), min(self.rows - 1, r1)
        if c0 > c1 or r0 > r1:
            return
        self.grid[r0 : r1 + 1, c0 : c1 + 1] = 1.0

    def inflate(self) -> None:
        """Inflate the lethal cells into normalized Nav2 costs (``nav2_cost / 254``)."""
        lethal = self.grid >= 1.0
        if not lethal.any():
            return
        dist_m = distance_transform_edt(~lethal) * self.resolution
        cost = nav2_inflation_cost(dist_m).astype(np.float32) / np.float32(LETHAL)
        np.maximum(self.grid, cost, out=self.grid)

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        """Convert world coordinates (m) to grid column/row indices."""
        gx = int(np.floor(self._cell_coord(x, self.origin_x)))
        gy = int(np.floor(self._cell_coord(y, self.origin_y)))
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> tuple[float, float]:
        """World coordinates (m) of the center of grid cell (gx, gy)."""
        x = (gx + 0.5) * self.resolution - self.origin_x
        y = (gy + 0.5) * self.resolution - self.origin_y
        return x, y

    def plan_path(
        self, start_x: float, start_y: float, goal_x: float, goal_y: float
    ) -> np.ndarray | None:
        """Raw NavFn-like plan, or None if unreachable.

        The A* cell-center chain with its first point replaced by the exact start and the exact
        goal appended. Callers post-process it with ``path_processing.process_path``.
        """
        start_grid = self.world_to_grid(start_x, start_y)
        goal_grid = self.world_to_grid(goal_x, goal_y)

        start_rc = (start_grid[1], start_grid[0])
        goal_rc = (goal_grid[1], goal_grid[0])

        if not (0 <= start_rc[0] < self.rows and 0 <= start_rc[1] < self.cols):
            return None
        if not (0 <= goal_rc[0] < self.rows and 0 <= goal_rc[1] < self.cols):
            return None

        # Crop to the start/goal bounding box plus 1 m of padding to speed up A*.
        padding = 20
        min_r = max(0, min(start_rc[0], goal_rc[0]) - padding)
        max_r = min(self.rows, max(start_rc[0], goal_rc[0]) + padding)
        min_c = max(0, min(start_rc[1], goal_rc[1]) - padding)
        max_c = min(self.cols, max(start_rc[1], goal_rc[1]) + padding)

        cropped_grid = self.grid[min_r:max_r, min_c:max_c]
        cropped_start = (start_rc[0] - min_r, start_rc[1] - min_c)
        cropped_goal = (goal_rc[0] - min_r, goal_rc[1] - min_c)

        cropped_path, _ = a_star(cropped_grid, cropped_start, cropped_goal, self.resolution)
        if not cropped_path:
            return None

        path = np.array(
            [self.grid_to_world(c + min_c, r + min_r) for r, c in cropped_path], dtype=np.float64
        )
        path[0] = (start_x, start_y)
        if not np.array_equal(path[-1], (goal_x, goal_y)):
            path = np.vstack([path, (goal_x, goal_y)])
        return path
