# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for the GridPlanner and A* pathfinding."""

import numpy as np

from andino_rl.envs.andino_nav_env import AndinoEnv
from andino_rl.envs.grid_planner import GridPlanner


def test_astar_no_obstacles():
    """Test A* planning when there are no obstacles."""
    planner = GridPlanner(width=52.0, height=52.0, resolution=0.1)
    planner.reset_grid()

    # Plan from (-2.0, -2.0) to (2.0, 2.0)
    path = planner.plan_path(-2.0, -2.0, 2.0, 2.0, num_points=100)
    assert path is not None
    assert len(path) == 100

    # Ensure endpoints are close to start and goal
    assert np.allclose(path[0], [-2.0, -2.0], atol=0.2)
    assert np.allclose(path[-1], [2.0, 2.0], atol=0.2)


def test_astar_with_obstacle():
    """Test A* planning when an obstacle blocks the straight line."""
    planner = GridPlanner(width=52.0, height=52.0, resolution=0.1)
    planner.reset_grid()

    # Place a large obstacle at (0.0, 0.0)
    planner.add_obstacle(0.0, 0.0, radius=1.0)
    planner.inflate_obstacles(inflation_radius=1.5)

    # Plan from (-3.0, 0.0) to (3.0, 0.0)
    path = planner.plan_path(-3.0, 0.0, 3.0, 0.0, num_points=100)
    assert path is not None
    assert len(path) == 100

    # Check that the path avoids the obstacle at (0.0, 0.0)
    for point in path:
        dist_to_obs = np.linalg.norm(point - np.array([0.0, 0.0]))
        assert dist_to_obs > 1.0


def test_astar_realistic():
    """Test realistic parameters matching AndinoEnv with obstacles."""
    planner = GridPlanner(width=52.0, height=52.0, resolution=0.1)
    planner.reset_grid()

    # Add 4 obstacles
    planner.add_obstacle(1.0, 2.0, radius=0.4)
    planner.add_obstacle(-2.0, -1.0, radius=0.4)
    planner.add_obstacle(0.0, 0.0, radius=0.4)
    planner.add_obstacle(3.0, -2.0, radius=0.4)
    planner.inflate_obstacles(inflation_radius=0.5)

    # Start and Goal
    start_x, start_y = -4.0, -4.0
    goal_x, goal_y = 4.0, 4.0

    path = planner.plan_path(start_x, start_y, goal_x, goal_y, num_points=400)
    assert path is not None
    assert len(path) == 400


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


def test_eval_render_callback_curriculum_mirroring(tmp_path):
    """Test that EvalRenderCallback correctly mirrors curriculum parameters from training_env."""
    from stable_baselines3.common.vec_env import DummyVecEnv

    from andino_rl.callbacks.eval_render import EvalRenderCallback

    # Create a vectorized training environment
    train_env = DummyVecEnv([lambda: AndinoEnv()])  # pylint: disable=unnecessary-lambda

    # Configure curriculum parameters on the training env
    train_env.env_method("set_obstacles_level", 4)
    train_env.env_method("set_curriculum_level", 4)
    train_env.env_method("set_goal_tolerances", 0.1, 0.1, 5)

    # Instantiate callback
    callback = EvalRenderCallback(
        env_kwargs={},
        run_dir=tmp_path,
        eval_freq=1000,
        n_episodes=1,
    )
    callback.model = MockModel(train_env)
    callback.num_timesteps = 12345

    # Run the evaluation
    callback._run_eval()

    # Check that the evaluation image was generated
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
