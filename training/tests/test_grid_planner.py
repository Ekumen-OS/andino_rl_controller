# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for the GridPlanner and A* pathfinding."""

import heapq
import math

import numpy as np
import pytest

from andino_rl.envs import grid_planner
from andino_rl.envs.andino_nav_env import AndinoEnv
from andino_rl.envs.costmap import INSCRIBED, LETHAL
from andino_rl.envs.grid_planner import (
    BLOCKED_COST,
    CELL_COST_WEIGHT,
    GridPlanner,
    a_star,
)


def test_astar_no_obstacles():
    """The raw plan is the cell-center chain with the exact start and goal at its ends."""
    planner = GridPlanner()
    path = planner.plan_path(-2.0, -2.0, 2.01, 2.0)
    assert path is not None
    assert np.array_equal(path[0], [-2.0, -2.0]) and np.array_equal(path[-1], [2.01, 2.0])
    centers = path[1:-1]
    for x, y in centers:
        gx, gy = planner.world_to_grid(x, y)
        assert planner.grid_to_world(gx, gy) == pytest.approx((x, y), abs=1e-12)
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    assert np.allclose(steps[(steps > 0.06)], 0.05 * np.sqrt(2)) and steps.min() >= 0.05 - 1e-12


def test_astar_goal_on_cell_center_not_duplicated():
    """A goal sitting exactly on the last cell center is not appended twice."""
    planner = GridPlanner()
    gx, gy = planner.grid_to_world(*planner.world_to_grid(1.0, 0.5))
    path = planner.plan_path(0.0, 0.0, gx, gy)
    assert np.array_equal(path[-1], [gx, gy])
    assert np.linalg.norm(path[-1] - path[-2]) > 1e-9


def test_astar_same_cell():
    """Start and goal in one cell plan the direct [start, goal] segment."""
    planner = GridPlanner()
    path = planner.plan_path(0.001, 0.001, 0.002, 0.003)
    assert np.array_equal(path, [[0.001, 0.001], [0.002, 0.003]])


def test_astar_with_obstacle():
    """Test A* planning when an obstacle blocks the straight line."""
    planner = GridPlanner()
    planner.add_obstacle(0.0, 0.0, radius=0.3)
    planner.inflate()

    path = planner.plan_path(-3.0, 0.0, 3.0, 0.0)
    assert path is not None
    # Inscribed cells (within 0.12 m of the obstacle) are never entered.
    assert np.min(np.linalg.norm(path, axis=1)) > 0.3 + 0.12


def test_astar_blocks_inscribed_cells():
    """A gap whose cells are all inscribed (cost 253) is not passable."""
    planner = GridPlanner()
    planner.add_box_obstacle(0.0, 0.6, 0.1, 0.5)
    planner.add_box_obstacle(0.0, -0.6, 0.1, 0.5)
    planner.inflate()
    gx, gy = planner.world_to_grid(0.0, 0.0)
    assert planner.grid[gy, gx] == pytest.approx(INSCRIBED / LETHAL)
    path = planner.plan_path(-0.8, 0.0, 0.8, 0.0)
    assert path is None or np.min(np.abs(path[:, 1])) > 0.5


def test_astar_leaves_inscribed_start():
    """A start inside the inscribed radius (robot drifted to a wall) can still plan out."""
    planner = GridPlanner()
    planner.add_box_obstacle(0.0, 0.0, 0.5, 0.5)
    planner.inflate()
    sx, sy = 0.5 + 0.075, 0.0
    gx, gy = planner.world_to_grid(sx, sy)
    assert planner.grid[gy, gx] == pytest.approx(INSCRIBED / LETHAL)
    path = planner.plan_path(sx, sy, 1.5, 0.0)
    assert path is not None and np.array_equal(path[0], [sx, sy])


def test_astar_cost_resolution_independent():
    """The planned cost in metres does not depend on the grid resolution."""
    costs = []
    for res in (0.05, 0.1):
        planner = GridPlanner(resolution=res)
        planner.grid.fill(0.4)
        r0, c0, k = planner.rows // 2, planner.cols // 2, round(0.5 / res)
        _, cost = a_star(planner.grid, (r0 - k, c0 - 2 * k), (r0 + k, c0 + 2 * k), res)
        costs.append(cost)
    straight, diagonal = 1.0, 1.0 * np.sqrt(2)
    assert costs[0] == pytest.approx(costs[1])
    assert costs[0] == pytest.approx((straight + diagonal) * (1 + CELL_COST_WEIGHT * 0.4), rel=1e-5)


def test_astar_realistic():
    """Test realistic parameters matching AndinoEnv with obstacles."""
    planner = GridPlanner()
    planner.add_obstacle(1.0, 2.0, radius=0.4)
    planner.add_obstacle(-2.0, -1.0, radius=0.4)
    planner.add_obstacle(0.0, 0.0, radius=0.4)
    planner.add_obstacle(3.0, -2.0, radius=0.4)
    planner.inflate()

    path = planner.plan_path(-4.0, -4.0, 4.0, 4.0)
    assert path is not None
    assert np.array_equal(path[[0, -1]], [[-4.0, -4.0], [4.0, 4.0]])


class MockLogger:
    """Mock logger for SB3 callbacks."""

    def record(self, key, value, exclude=None):  # pylint: disable=unused-argument
        """Mock record method."""


class MockModel:
    """Mock SB3 model."""

    def __init__(self, env=None):
        """Mock model initialization."""
        self.env = env
        self.logger = MockLogger()

    def predict(self, obs, deterministic=True):  # pylint: disable=unused-argument
        """Mock predict method."""
        return np.zeros(2, dtype=np.float32), None

    def get_env(self):
        """Mock get_env method."""
        return self.env


def test_threaded_eval_mirrors_curriculum(tmp_path):
    """ThreadedEvalCallback evaluates with the training env's live curriculum settings."""
    from stable_baselines3.common.vec_env import DummyVecEnv

    from andino_rl.callbacks import ThreadedEvalCallback

    train_env = DummyVecEnv([lambda: AndinoEnv()])  # pylint: disable=unnecessary-lambda
    train_env.env_method("set_obstacles_level", 1)
    train_env.env_method("set_curriculum_level", 4)
    train_env.env_method("set_goal_tolerances", 0.1, 0.1)

    callback = ThreadedEvalCallback(env_kwargs={}, run_dir=tmp_path, eval_freq=1000, n_episodes=1)
    model = MockModel(train_env)
    callback.init_callback(model)  # type: ignore[arg-type]

    curriculum = callback._read_curriculum()
    assert curriculum is not None
    assert curriculum["_obstacles_level"] == 1
    assert curriculum["_curriculum_level"] == 4
    assert curriculum["_pos_tol"] == pytest.approx(0.1)

    results = callback._evaluate(model, curriculum, ts=12345)
    assert "success_rate_clean" in results

    expected_img = tmp_path / "eval_traj_0000012345.png"
    assert expected_img.exists()
    assert expected_img.stat().st_size > 0

    train_env.close()


def test_add_box_obstacle():
    """Test that box obstacles are rasterized onto the grid correctly."""
    planner = GridPlanner(width=10.0, height=10.0, resolution=0.1)
    planner.reset_grid()

    # Add a box obstacle at (1.0, 1.0) with half-extents (0.5, 0.5)
    planner.add_box_obstacle(1.0, 1.0, 0.5, 0.5)

    # Check that cells inside the box are marked as obstacles (1.0)
    # The box spans [0.5, 1.5] in X, and [0.5, 1.5] in Y.
    # (1.0, 1.0) is inside, (0.6, 0.6) is inside, (1.4, 1.4) is inside
    gx_mid, gy_mid = planner.world_to_grid(1.0, 1.0)
    assert planner.grid[gy_mid, gx_mid] == 1.0

    gx_low, gy_low = planner.world_to_grid(0.6, 0.6)
    assert planner.grid[gy_low, gx_low] == 1.0

    gx_high, gy_high = planner.world_to_grid(1.4, 1.4)
    assert planner.grid[gy_high, gx_high] == 1.0

    # (2.0, 2.0) is outside the box and should be free (0.0)
    gx_out, gy_out = planner.world_to_grid(2.0, 2.0)
    assert planner.grid[gy_out, gx_out] == 0.0


def _reference_a_star(
    grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int], resolution: float
) -> tuple[list[tuple[int, int]], float]:
    """Plain-Python A* that the compiled ``a_star`` must match exactly."""
    neighbors = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]

    def heuristic(a, b):
        dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
        return (dx + dy) + (math.sqrt(2) - 2) * min(dx, dy)

    rows, cols = grid.shape
    blocked = (grid >= BLOCKED_COST).tolist()
    weight = (1.0 + CELL_COST_WEIGHT * grid.astype(np.float64)).tolist()
    diag = math.sqrt(2) * resolution

    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    gscore = {start: 0.0}
    closed: set[tuple[int, int]] = set()
    oheap = [(heuristic(start, goal) * resolution, start)]

    while oheap:
        current = heapq.heappop(oheap)[1]
        if current in closed:
            continue
        if current == goal:
            data = [current]
            while current in came_from:
                current = came_from[current]
                data.append(current)
            return data[::-1], gscore[goal]

        closed.add(current)
        g_cur = gscore[current]
        for i, j in neighbors:
            r, c = current[0] + i, current[1] + j
            if not (0 <= r < rows and 0 <= c < cols) or blocked[r][c]:
                continue
            neighbor = (r, c)
            if neighbor in closed:
                continue
            step = diag if i != 0 and j != 0 else resolution
            tentative = g_cur + step * weight[r][c]
            if tentative < gscore.get(neighbor, math.inf):
                came_from[neighbor] = current
                gscore[neighbor] = tentative
                heapq.heappush(
                    oheap, (tentative + heuristic(neighbor, goal) * resolution, neighbor)
                )

    return [], math.inf


def test_astar_matches_python_reference():
    """Cells, tie-breaking and cost equal the plain-Python A*, including unreachable goals."""
    rng = np.random.default_rng(0)
    reached = unreachable = 0
    for _ in range(60):
        planner = GridPlanner(width=3.0, height=2.5)
        for _ in range(rng.integers(0, 16)):
            planner.add_obstacle(rng.uniform(-1.5, 1.5), rng.uniform(-1.2, 1.2), 0.06)
        planner.inflate()
        start, goal = (
            (int(rng.integers(planner.rows)), int(rng.integers(planner.cols))) for _ in range(2)
        )
        cells, cost = a_star(planner.grid, start, goal, planner.resolution)
        assert (cells, cost) == _reference_a_star(planner.grid, start, goal, planner.resolution)
        reached += bool(cells)
        unreachable += not cells
    assert reached and unreachable


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("cannot cache function: no locator available"),
        OSError("no space left on device"),
        EOFError("ran out of input"),
    ],
    ids=["no-cache-dir", "full-disk", "damaged-cache"],
)
def test_compile_falls_back_without_cache(monkeypatch, error):
    """A function still compiles when Numba cannot use its on-disk cache."""
    real_njit = grid_planner.njit

    def njit_without_cache(signature, cache=False):
        if cache:
            raise error
        return real_njit(signature)

    monkeypatch.setattr(grid_planner, "njit", njit_without_cache)
    add_one = grid_planner._compile("int64(int64)")(lambda x: x + 1)
    assert add_one(1) == 2
