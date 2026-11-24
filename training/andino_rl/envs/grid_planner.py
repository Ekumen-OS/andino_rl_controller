# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Occupancy-grid path planning (A* + B-spline smoothing)."""

import heapq

import numpy as np
from scipy.interpolate import splev, splprep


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
    """Center-origin occupancy grid that rasterizes obstacles and plans smoothed paths."""

    def __init__(self, width: float = 20.0, height: float = 20.0, resolution: float = 0.1):
        self.width = width
        self.height = height
        self.resolution = resolution
        self.cols = int(width / resolution)
        self.rows = int(height / resolution)
        self.grid = np.zeros((self.rows, self.cols), dtype=np.float32)

        self.origin_x = width / 2.0
        self.origin_y = height / 2.0

    def reset_grid(self):
        """Clear the grid back to all-free."""
        self.grid.fill(0.0)

    def add_obstacle(self, x: float, y: float, radius: float):
        """Rasterizes a circular obstacle onto the grid."""
        gx, gy = self.world_to_grid(x, y)
        r_grid = int(np.ceil(radius / self.resolution))

        for i in range(-r_grid, r_grid + 1):
            for j in range(-r_grid, r_grid + 1):
                if i * i + j * j <= r_grid * r_grid:
                    r = gy + i
                    c = gx + j
                    if 0 <= r < self.rows and 0 <= c < self.cols:
                        self.grid[r, c] = 1.0

    def add_box_obstacle(self, x: float, y: float, size_x: float, size_y: float):
        """Rasterizes a box (half-extents size_x, size_y) obstacle onto the grid."""
        min_x = x - size_x
        max_x = x + size_x
        min_y = y - size_y
        max_y = y + size_y

        g_min_x, g_min_y = self.world_to_grid(min_x, min_y)
        g_max_x, g_max_y = self.world_to_grid(max_x, max_y)

        g_min_x = max(0, min(g_min_x, self.cols - 1))
        g_max_x = max(0, min(g_max_x, self.cols - 1))
        g_min_y = max(0, min(g_min_y, self.rows - 1))
        g_max_y = max(0, min(g_max_y, self.rows - 1))

        self.grid[g_min_y : g_max_y + 1, g_min_x : g_max_x + 1] = 1.0

    def inflate_obstacles(self, inflation_radius: float, cost_scaling: float = 4.0):
        """Inflate obstacles with Nav2-style exponential cost decay."""
        from scipy.ndimage import distance_transform_edt

        if np.max(self.grid) == 0:
            return

        dist_m = distance_transform_edt(self.grid == 0) * self.resolution

        mask = dist_m < inflation_radius
        cost = np.exp(-cost_scaling * dist_m[mask]).astype(np.float32)
        self.grid[mask] = np.maximum(self.grid[mask], cost)

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        """Convert world coordinates (m) to grid column/row indices."""
        gx = int((x + self.origin_x) / self.resolution)
        gy = int((y + self.origin_y) / self.resolution)
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> tuple[float, float]:
        """Convert grid column/row indices back to world coordinates (m)."""
        x = gx * self.resolution - self.origin_x
        y = gy * self.resolution - self.origin_y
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

        # Crop to the start/goal bounding box plus 50 cells of padding to speed up A*.
        padding = 50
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
