# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the costmap patch, clearance reward, and obstacle injection."""

import numpy as np

from andino_rl.envs import AndinoEnv


def test_episode_budget_headroom_for_obstacles():
    """The auto episode budget grants OBSTACLE_STEP_ALLOWANCE extra steps per injected obstacle."""
    env = AndinoEnv()  # max_episode_steps=None -> auto budget enabled
    seg_len = 5.0

    env.obs_positions = []
    env._update_episode_budget(seg_len)
    base = env._max_episode_steps

    env.obs_positions = [(0.0, 0.0), (1.0, 1.0)]
    env._update_episode_budget(seg_len)
    with_obs = env._max_episode_steps

    assert with_obs > base
    if base + 2 * AndinoEnv.OBSTACLE_STEP_ALLOWANCE <= AndinoEnv.MAX_EPISODE_STEPS:
        assert with_obs - base == 2 * AndinoEnv.OBSTACLE_STEP_ALLOWANCE
    env.close()


def test_footprint_cost_and_reward_terms():
    """reward() exposes the clearance term and footprint cost in its info dict.

    At obstacles_level 0 (default), both are zero because the clearance shaping is gated off.
    """
    env = AndinoEnv()
    env.reset(seed=0)
    _reward, info = env.reward(docked=False)
    assert "reward_clearance" in info
    assert "_footprint_cost" in info
    assert info["reward_clearance"] == 0.0
    assert info["_footprint_cost"] == 0.0
    env.close()


def test_collision_terminates_with_penalty():
    """A footprint fully inside an obstacle terminates the episode with a penalty."""
    env = AndinoEnv()
    env.reset(seed=0)
    env.set_obstacles_level(1)  # gating: collision only fires at obstacles_level > 0
    px, py = env.chassis_pos
    gp = env._grid_planner
    gp.add_obstacle(float(px), float(py), radius=0.3)  # covers the footprint ring
    _obs, reward, terminated, _trunc, info = env.step(np.zeros(2, dtype=np.float32))
    assert terminated is True
    assert info["term_reason"] == "collision"
    assert reward < 0.0
    env.close()


def test_clearance_gated_off_at_level_zero():
    """With obstacles_level 0, clearance penalty and footprint cost are zero (gated off)."""
    env = AndinoEnv()
    env.set_obstacles_level(0)
    env.reset(seed=0)
    _r, info = env.reward(docked=False)
    assert info["reward_clearance"] == 0.0
    assert info["_footprint_cost"] == 0.0
    env.close()


def test_clearance_active_with_obstacles():
    """With obstacles_level > 0 and an obstacle under the footprint, the penalty is negative."""
    env = AndinoEnv()
    env.set_obstacles_level(1)
    env.reset(seed=0)
    px, py = env.chassis_pos
    env._grid_planner.add_obstacle(float(px), float(py), radius=0.2)
    _r, info = env.reward(docked=False)
    assert info["_footprint_cost"] > 0.0
    assert info["reward_clearance"] < 0.0
    env.close()


def test_costmap_patch_values_in_unit_range():
    """Costmap patch costs are inflation values clamped to [0, 1]."""
    env = AndinoEnv()
    obs, _ = env.reset(seed=0)
    patch = obs["costmap"]
    assert patch.shape == (1, AndinoEnv.PATCH_SIZE, AndinoEnv.PATCH_SIZE)
    assert np.all(patch >= 0.0) and np.all(patch <= 1.0)
    env.close()


def test_costmap_patch_reads_grid_cost():
    """A patch over a known obstacle cell reads high cost; free area reads ~0."""
    env = AndinoEnv()
    env.reset(seed=0)
    px, py = env.chassis_pos
    yaw = env.chassis_yaw
    gp = env._grid_planner
    gp.reset_grid()
    # obstacle 0.45 m in front of the robot (body frame), converted to world:
    ox = px + np.cos(yaw) * 0.45
    oy = py + np.sin(yaw) * 0.45
    gp.add_obstacle(ox, oy, radius=0.1)
    gp.inflate_obstacles(inflation_radius=0.5)
    patch = env._local_costmap_patch()
    assert patch.shape == (env.PATCH_SIZE, env.PATCH_SIZE)
    assert np.max(patch) > 0.8  # obstacle is captured in the local patch
    assert env._grid_cost_at_body(0.45, 0.0) > 0.9  # on the obstacle
    assert env._grid_cost_at_body(-0.45, 0.0) < 0.1  # behind, free
    env.close()


def test_unplanned_obstacles_injected_on_path():
    """Unplanned obstacles are placed on the path, hidden from A* but visible in grid."""
    env = AndinoEnv()
    env.set_max_path_length(4.5)
    env.set_obstacles_level(1)
    env.reset(seed=42)
    if env.unplanned_obs_positions:
        path = env.path
        for ox, oy in env.unplanned_obs_positions:
            dmin = float(min(np.hypot(path[:, 0] - ox, path[:, 1] - oy)))
            assert dmin < 0.25, (
                f"unplanned obstacle ({ox:.2f},{oy:.2f}) not on path (dmin={dmin:.2f})"
            )
            gx, gy = env._grid_planner.world_to_grid(ox, oy)
            assert env._grid_planner.grid[gy, gx] == 1.0
    env.close()


def test_obstacles_level_zero_no_injection():
    """At level 0 no obstacles are injected; obs_positions stays empty."""
    env = AndinoEnv()
    env.set_obstacles_level(0)
    env.reset(seed=1)
    assert not env.obs_positions
    env.close()


def test_obstacles_reliably_placed_on_path():
    """On-path injection places an obstacle in most episodes, always near the final path."""
    env = AndinoEnv()
    env.set_max_path_length(3.5)
    env.set_obstacles_level(1)
    n_eps = 20
    placed_eps = 0
    for seed in range(n_eps):
        env.reset(seed=seed)
        if env.obs_positions:
            placed_eps += 1
            path = env.path
            for ox, oy in env.obs_positions:
                dmin = float(min(np.hypot(path[:, 0] - ox, path[:, 1] - oy)))
                assert dmin < 0.8, f"obstacle ({ox:.2f},{oy:.2f}) abandoned {dmin:.2f} m from path"
    assert placed_eps >= 14, f"only {placed_eps}/{n_eps} episodes placed an obstacle"
    env.close()


def test_clearance_deadzone_no_penalty_when_clear():
    """With a clear footprint (cost below the deadzone) the clearance penalty is zero."""
    env = AndinoEnv()
    env.set_obstacles_level(1)
    env.reset(seed=0)
    env._grid_planner.reset_grid()  # fully clear grid -> footprint cost 0
    _r, info = env.reward(docked=False)
    assert info["_footprint_cost"] == 0.0
    assert info["reward_clearance"] == 0.0
    env.close()


def test_clearance_deadzone_penalizes_close():
    """A footprint well above the deadzone yields a negative clearance penalty."""
    env = AndinoEnv()
    env.set_obstacles_level(1)
    env.reset(seed=0)
    px, py = env.chassis_pos
    env._grid_planner.reset_grid()
    env._grid_planner.add_obstacle(float(px), float(py), radius=0.3)  # robot inside -> cost ~1
    _r, info = env.reward(docked=False)
    assert info["_footprint_cost"] > env.CLEARANCE_DEADZONE
    assert info["reward_clearance"] < 0.0
    env.close()
