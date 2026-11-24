# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Occupancy-grid path planning (A* + B-spline smoothing)."""

import heapq

import numpy as np
from scipy.interpolate import splev, splprep
from scipy.ndimage import distance_transform_edt

from .costmap import LETHAL, RESOLUTION, nav2_inflation_cost

# Absorbs float error when a box edge falls exactly on a cell boundary.
_EDGE_EPS = 1e-6


def heuristic(a: tuple[int, int], b: tuple[int, int]) -> float:
    """Diagonal distance heuristic."""
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])

    return (dx + dy) + (np.sqrt(2) - 2) * min(dx, dy)


def a_star(
    grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]
) -> list[tuple[int, int]]:
    """A* algorithm on a 2D grid. 0 is free, 1 is obstacle."""
    neighbors = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    close_set = set()
    came_from = {}
    gscore = {start: 0.0}
    fscore = {start: heuristic(start, goal)}
    oheap = []
    heapq.heappush(oheap, (fscore[start], start))

    rows, cols = grid.shape

    while oheap:
        current = heapq.heappop(oheap)[1]

        if current == goal:
            data = []
            while current in came_from:
                data.append(current)
                current = came_from[current]
            data.append(start)
            return data[::-1]

        close_set.add(current)
        for i, j in neighbors:
            neighbor = current[0] + i, current[1] + j
            if 0 <= neighbor[0] < rows and 0 <= neighbor[1] < cols:
                if grid[neighbor[0]][neighbor[1]] >= 1.0:
                    continue

                step_cost = 1.414 if i != 0 and j != 0 else 1.0

                cell_cost = grid[neighbor[0]][neighbor[1]]
                tentative_g_score = gscore[current] + step_cost + cell_cost * 5.0

                if neighbor in close_set and tentative_g_score >= gscore.get(
                    neighbor, float("inf")
                ):
                    continue

                if tentative_g_score < gscore.get(neighbor, float("inf")):
                    came_from[neighbor] = current
                    gscore[neighbor] = tentative_g_score
                    fscore[neighbor] = tentative_g_score + heuristic(neighbor, goal)
                    heapq.heappush(oheap, (fscore[neighbor], neighbor))

    return []


def smooth_path(path: list[tuple[int, int]], num_points: int = 400) -> np.ndarray:
    """Smooths a grid path using B-splines."""
    if len(path) < 2:
        return np.array(path, dtype=np.float64)

    path_arr = np.array(path)
    x = path_arr[:, 0]
    y = path_arr[:, 1]

    mask = np.ones(len(x), dtype=bool)
    mask[1:] = (x[1:] != x[:-1]) | (y[1:] != y[:-1])
    x = x[mask]
    y = y[mask]

    if len(x) <= 3:
        t = np.linspace(0, 1, len(x))
        t_new = np.linspace(0, 1, num_points)
        x_new = np.interp(t_new, t, x)
        y_new = np.interp(t_new, t, y)
        return np.column_stack([x_new, y_new])

    k = min(3, len(x) - 1)
    tck = splprep([x, y], s=2.0, k=k)[0]
    u_new = np.linspace(0, 1, num_points)
    x_new, y_new = splev(u_new, tck)
    return np.column_stack([x_new, y_new])


class GridPlanner:
    """Center-origin grid holding normalized Nav2 costs (``cost / 254``); plans smoothed paths."""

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
        self, start_x: float, start_y: float, goal_x: float, goal_y: float, num_points: int = 400
    ) -> np.ndarray | None:
        """Plan a smoothed world-space path from start to goal, or None if unreachable."""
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

        cropped_path = a_star(cropped_grid, cropped_start, cropped_goal)
        if not cropped_path:
            return None

        path_rc = [(r + min_r, c + min_c) for r, c in cropped_path]
        path_xy = [self.grid_to_world(c, r) for r, c in path_rc]
        smooth = smooth_path(path_xy, num_points)

        smooth[0] = [start_x, start_y]
        smooth[-1] = [goal_x, goal_y]
        return smooth
