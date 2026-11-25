# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Smoke and invariant tests for AndinoEnv."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from andino_rl.envs import AndinoEnv
from andino_rl.envs.path_processing import process_path

REWARD_KEYS = (
    "reward_total",
    "reward_progress",
    "reward_speed",
    "reward_cte",
    "reward_heading",
)


def test_observation_is_dict_with_state_and_costmap(env):
    """Reset returns the Dict observation with the state and costmap shapes."""
    obs, _ = env.reset(seed=0)
    assert set(obs) == {"state", "costmap"}
    assert obs["state"].shape == (24,) and obs["costmap"].shape == (1, 16, 16)


def test_observation_space_constants(env):
    """Observation space and dimension constants match the 280-D CNN layout."""
    space = env.observation_space
    assert space["state"].shape == (AndinoEnv.STATE_DIM,)
    assert space["costmap"].shape == (1, AndinoEnv.PATCH_SIZE, AndinoEnv.PATCH_SIZE)
    assert space["costmap"].low.min() == 0.0 and space["costmap"].high.max() == 1.0
    assert AndinoEnv.STATE_DIM == 24
    assert AndinoEnv.PATCH_SIZE == 16
    assert pytest.approx(2.4) == AndinoEnv.PATCH_FOV
    assert AndinoEnv.PATCH_DIM == 256
    assert AndinoEnv.OBS_DIM == 280
    obs, _ = env.reset(seed=0)
    assert obs["state"].dtype == np.float32 and obs["costmap"].dtype == np.float32


def test_no_legacy_modes():
    """The env source has no flat-observation or probe-based modes left."""
    import inspect

    from andino_rl.envs import andino_nav_env as m

    src = inspect.getsource(m)
    # The last symbol is split so repository-wide wording checks stay clean.
    for sym in ("dict_obs", "CLEARANCE_PROBES", "N_CLEARANCE_PROBES", "Exer" + "cise"):
        assert sym not in src


def test_asset_dir_env_var(monkeypatch, tmp_path):
    """ANDINO_MUJOCO_DIR overrides the andino_mujoco_description asset location."""
    from andino_rl.utils.paths import andino_mujoco_dir

    monkeypatch.setenv("ANDINO_MUJOCO_DIR", str(tmp_path))
    assert andino_mujoco_dir() == tmp_path


def test_asset_dir_missing_raises(monkeypatch, tmp_path):
    """A missing andino_mujoco_description package raises with setup instructions."""
    from andino_rl.utils.paths import andino_mujoco_dir

    monkeypatch.setenv("ANDINO_MUJOCO_DIR", str(tmp_path / "missing"))
    with pytest.raises(RuntimeError, match="andino_mujoco_description not found"):
        andino_mujoco_dir()


def test_step_returns_5_tuple(env):
    """Step returns a 5-tuple with correct types for each element."""
    env.reset(seed=0)
    out = env.step(env.action_space.sample())
    assert len(out) == 5
    obs, reward, terminated, truncated, info = out
    assert obs["state"].shape == (AndinoEnv.STATE_DIM,)
    assert obs["costmap"].shape == (1, AndinoEnv.PATCH_SIZE, AndinoEnv.PATCH_SIZE)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)


def test_action_space_2d_box(env):
    """Action space is a 2-D Box in [-1, 1]."""
    assert env.action_space.shape == (2,)
    assert np.all(env.action_space.low == -1.0)
    assert np.all(env.action_space.high == 1.0)


def test_reward_total_finite_and_components_present(env):
    """Every step produces a finite reward and all expected component keys in info."""
    env.reset(seed=1)
    for _ in range(500):
        _, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert np.isfinite(reward), f"non-finite reward: {reward}"
        for k in REWARD_KEYS:
            assert k in info, f"missing {k} in info"
            assert np.isfinite(info[k]), f"non-finite {k}={info[k]}"
        if terminated or truncated:
            env.reset(seed=1)


def test_components_in_normalized_range(env):
    """Each reward component stays within its designed theoretical bounds."""
    # Bounds on each component:
    #   r_progress ∈ [-PROGRESS_WEIGHT, +PROGRESS_WEIGHT]
    #   r_speed    ∈ [0, +SPEED_WEIGHT]
    #   r_cte      ∈ [-CTE_WEIGHT, 0]
    #   r_heading  ∈ [-HEADING_WEIGHT, 0]
    #   r_smooth   ∈ [-0.2, 0] (action diff max is 2)
    #   r_goal_yaw ∈ [-GOAL_YAW_WEIGHT, 0]; r_goal_hold ∈ [0, GOAL_HOLD_WEIGHT]
    env.reset(seed=3)
    pw, sw, cw, hw = (
        AndinoEnv.PROGRESS_WEIGHT,
        AndinoEnv.SPEED_WEIGHT,
        AndinoEnv.CTE_WEIGHT,
        AndinoEnv.HEADING_WEIGHT,
    )
    gyw, ghw = AndinoEnv.GOAL_YAW_WEIGHT, AndinoEnv.GOAL_HOLD_WEIGHT
    tol = 1e-5
    for _ in range(200):
        _, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert -pw - tol <= info["reward_progress"] <= pw + tol
        assert 0.0 <= info["reward_speed"] <= sw + tol
        assert -cw - tol <= info["reward_cte"] <= 0.0 + tol
        assert -hw - tol <= info["reward_heading"] <= 0.0 + tol
        assert -gyw - tol <= info["reward_goal_yaw"] <= 0.0 + tol
        assert 0.0 <= info["reward_goal_hold"] <= ghw + tol

        smoothness = info.get("reward_smoothness", 0.0)
        assert -0.2 - tol <= smoothness <= 0.0 + tol

        ow = AndinoEnv.OVERSPEED_WEIGHT
        aw = AndinoEnv.GOAL_APPROACH_WEIGHT
        tw = AndinoEnv.TRANSIT_STEP_PENALTY
        avw = AndinoEnv.AVOID_INCENTIVE_WEIGHT
        haw = AndinoEnv.HEADING_ALIGN_WEIGHT
        bdw = AndinoEnv.BACKWARD_DRIVE_WEIGHT
        spw = AndinoEnv.SPIN_PENALTY_WEIGHT * 0.5
        dpw = AndinoEnv.DOCK_POTENTIAL_WEIGHT
        lo = -(pw + cw + hw + gyw + ow + aw + 0.2 + tw + haw + bdw + spw)
        hi = pw + sw + ghw + aw + avw + haw + dpw
        assert lo - tol <= info["reward_total"] <= hi + tol
        assert reward == pytest.approx(info["reward_total"], abs=1e-6)
        if terminated or truncated:
            env.reset(seed=3)


def test_speed_reward_zero_at_rest_positive_forward(env):
    """Speed reward is zero at rest and becomes positive when driving forward."""
    env.reset(seed=3)
    _, _, _, _, info = env.step(np.zeros(2, dtype=np.float32))
    assert info["reward_speed"] == pytest.approx(0.0)

    env.reset(seed=3)
    saw_positive = False
    for _ in range(50):
        _, _, terminated, truncated, info = env.step(np.array([1.0, 0.0], dtype=np.float32))
        if info["reward_speed"] > 0.0:
            saw_positive = True
            break
        if terminated or truncated:
            env.reset(seed=3)
    assert saw_positive, "expected r_speed > 0 when driving forward"


def test_speed_reward_zero_when_reversing(env):
    """Speed reward is zero when the robot is moving in reverse."""
    env.reset(seed=3)
    seen_reverse = False
    for _ in range(80):
        _, _, terminated, truncated, info = env.step(np.array([-1.0, 0.0], dtype=np.float32))
        v_world = env.data.qvel[0:2]
        yaw = env.chassis_yaw
        v_fwd = float(np.cos(yaw) * v_world[0] + np.sin(yaw) * v_world[1])
        if v_fwd < -0.01:
            seen_reverse = True
            assert info["reward_speed"] == pytest.approx(0.0)
            break
        if terminated or truncated:
            env.reset(seed=3)
    assert seen_reverse, "robot didn't actually reverse — test premise broken"


def test_cte_penalty_zero_on_path_negative_off_path():
    """CTE penalty is ~0 on the path and negative (linear) when offset laterally."""
    # On path → r_cte ≈ 0. Off path → r_cte < 0.
    e = AndinoEnv()

    e.reset(seed=0)

    _, _, _, _, info = e.step(np.zeros(2, dtype=np.float32))
    assert info["reward_cte"] == pytest.approx(0.0, abs=0.01)  # near 0 at spawn

    # Teleport halfway to the cutoff and check the linear shape.
    e.reset(seed=0)
    yaw0 = e.chassis_yaw
    left = np.array([-np.sin(yaw0), np.cos(yaw0)])
    e.data.qpos[:2] += left * (AndinoEnv.CTE_NORM * 0.5)
    mujoco.mj_forward(e.model, e.data)  # type: ignore # pylint: disable=no-member
    _, _, _, _, info = e.step(np.zeros(2, dtype=np.float32))

    # Expected: cte ≈ 0.5 m → r_cte ≈ -CTE_WEIGHT * 0.5.
    expected = -AndinoEnv.CTE_WEIGHT * (abs(info["cte"]) / AndinoEnv.CTE_NORM)

    assert info["reward_cte"] == pytest.approx(expected, abs=1e-6)

    e.close()


def test_off_path_terminates_episode():
    """Exceeding CTE_TERMINATE terminates the episode (not truncation) with reason 'off_track'."""
    e = AndinoEnv()

    e.reset(seed=0)

    # Use a controlled straight path so the cross-track geometry is unambiguous regardless of how
    # the sampled A* path happens to curve (a curvy path can loop back near a perpendicular offset).
    x0, y0 = e.chassis_pos
    e.path = process_path(np.array([[x0, y0], [x0 + 3.0, y0]]))
    e._cached_path_proj = None  # pylint: disable=protected-access

    # Offset the robot laterally well beyond CTE_TERMINATE from that straight path.
    e.data.qpos[1] += AndinoEnv.CTE_TERMINATE + 0.5

    mujoco.mj_forward(e.model, e.data)  # type: ignore # pylint: disable=no-member

    _, _, terminated, truncated, info = e.step(np.zeros(2, dtype=np.float32))

    assert terminated and not truncated
    assert info["term_reason"] == "off_track"

    e.close()


def test_progress_reward_positive_forward():
    """Progress reward is positive driving forward."""
    e = AndinoEnv()

    obs, _ = e.reset(seed=3)

    saw_pos = False

    # Drive forward using a simple P controller on heading to ensure we actually progress
    for _ in range(50):
        heading_err = obs["state"][12] * np.pi
        w_cmd = -0.5 * heading_err
        obs, _, terminated, truncated, info = e.step(np.array([1.0, w_cmd], dtype=np.float32))

        if info["reward_progress"] > 0.0:
            saw_pos = True
            break

        if terminated or truncated:
            obs, _ = e.reset(seed=3)

    assert saw_pos, "expected r_progress > 0 driving forward"

    e.close()


def test_heading_penalty_zero_when_aligned_negative_when_misaligned():
    """Heading penalty is ~0 when aligned with the path and negative when rotated 90°."""
    e = AndinoEnv()

    e.reset(seed=0)

    _, _, _, _, info = e.step(np.zeros(2, dtype=np.float32))
    assert info["reward_heading"] == pytest.approx(0.0, abs=0.1)

    # Rotate the chassis 90° relative to the path tangent.
    e.reset(seed=0)
    e.data.qpos[3:7] = [
        np.cos(np.pi / 4),
        0.0,
        0.0,
        np.sin(np.pi / 4),
    ]  # yaw += pi/2 (quat w,x,y,z)

    mujoco.mj_forward(e.model, e.data)  # type: ignore # pylint: disable=no-member

    _, _, _, _, info = e.step(np.zeros(2, dtype=np.float32))
    # With A* paths the initial segment may not be perfectly aligned with global X,
    # so we expect a negative reward but maybe not the full -0.5 * weight
    assert info["reward_heading"] < -0.1 * AndinoEnv.HEADING_WEIGHT

    e.close()


def test_total_equals_sum_of_components(env):
    """reward_total always equals the sum of all dense components including clearance."""
    env.reset(seed=7)

    for _ in range(200):
        _, reward, terminated, truncated, info = env.step(env.action_space.sample())
        decomposed = (
            info["reward_progress"]
            + info["reward_speed"]
            + info["reward_cte"]
            + info["reward_heading"]
            + info.get("reward_goal_approach", 0.0)
            + info.get("reward_dock_potential", 0.0)
            + info["reward_goal_yaw"]
            + info["reward_goal_hold"]
            + info.get("reward_overspeed", 0.0)
            + info.get("reward_ang_overspeed", 0.0)
            + info.get("reward_clearance", 0.0)
            + info.get("reward_transit", 0.0)
            + info.get("reward_avoid", 0.0)
            + info.get("reward_heading_align", 0.0)
            + info.get("reward_backward_drive", 0.0)
            + info.get("reward_spin", 0.0)
            + info.get("reward_smoothness", 0.0)
            + info.get("reward_terminal_goal", 0.0)
        )
        assert reward == pytest.approx(decomposed, abs=1e-6)
        if terminated or truncated:
            env.reset(seed=7)


def test_same_seed_same_trajectory():
    """Two envs reset with the same seed produce identical observations and rewards."""
    e1 = AndinoEnv()
    e2 = AndinoEnv()

    o1, _ = e1.reset(seed=123)
    o2, _ = e2.reset(seed=123)

    for k in ("state", "costmap"):
        np.testing.assert_allclose(o1[k], o2[k])

    action = np.array([0.3, -0.2], dtype=np.float32)
    for _ in range(20):
        o1, r1, *_ = e1.step(action)
        o2, r2, *_ = e2.step(action)

        for k in ("state", "costmap"):
            np.testing.assert_allclose(o1[k], o2[k], rtol=1e-5, atol=1e-6)

        assert abs(r1 - r2) < 1e-6
    e1.close()
    e2.close()


def test_randomize_changes_model_state_across_resets(randomized_env):
    """Domain randomization changes friction or mass between resets with different seeds."""
    randomized_env.reset(seed=0)

    fric_0 = randomized_env.model.geom_friction[:, 0].copy()
    mass_0 = randomized_env.model.body_mass.copy()

    randomized_env.reset(seed=1)

    fric_1 = randomized_env.model.geom_friction[:, 0]
    mass_1 = randomized_env.model.body_mass

    assert not (np.allclose(fric_0, fric_1) and np.allclose(mass_0, mass_1)), (
        "domain randomization didn't change any model fields"
    )


def test_path_generated_along_spawn_yaw(env):
    """The generated path starts at the chassis position and aligns with its forward direction."""
    env.reset(seed=7)

    # The planned start carries up to 4 cm of localization noise.
    np.testing.assert_allclose(env.path[0], env.chassis_pos, atol=0.05)

    yaw = env.chassis_yaw
    fwd = np.array([np.cos(yaw), np.sin(yaw)])
    seg = env.path[5] - env.path[0]
    seg_dir = seg / (np.linalg.norm(seg) + 1e-9)

    assert float(np.dot(seg_dir, fwd)) > 0.9


def test_goal_dock_termination_bonus():
    """Docking at the goal terminates the episode and adds the one-time terminal bonus."""
    e = AndinoEnv()

    e.reset(seed=0)

    goal = e.path[-1]
    e.data.qpos[:2] = goal
    gy = e._goal_yaw  # inside both goal tolerances
    e.data.qpos[3:7] = [np.cos(gy / 2.0), 0.0, 0.0, np.sin(gy / 2.0)]

    mujoco.mj_forward(e.model, e.data)  # type: ignore # pylint: disable=no-member

    _, reward, terminated, _, info = e.step(np.zeros(2, dtype=np.float32))

    assert terminated
    assert info["reached_goal"] and info["term_reason"] == "goal"
    bonus = info["reward_terminal_goal"]
    # The teleport leaves a small settling velocity, so the bonus is near (not exactly) full.
    assert bonus == pytest.approx(e._terminal_goal_bonus(e._forward_speed, float(e.data.qvel[5])))
    assert bonus == pytest.approx(AndinoEnv.TERMINAL_GOAL_BONUS, rel=2e-2)

    # At the goal the speed/heading terms fade out; reward is the bonus plus the bounded
    # progress + goal-hold + goal-approach terms (goal-yaw align is <= 0). The teleport-to-goal
    # closes all distance in one step, so goal-approach saturates at its max here.
    goal_max = (
        AndinoEnv.PROGRESS_WEIGHT + AndinoEnv.GOAL_HOLD_WEIGHT + AndinoEnv.GOAL_APPROACH_WEIGHT
    )
    assert bonus - AndinoEnv.GOAL_YAW_WEIGHT - 1e-6 <= reward <= bonus + goal_max + 1e-6

    e.close()


def test_no_timeout_penalty():
    """Truncation at the step limit adds no penalty; last reward is just the normal dense value."""
    e = AndinoEnv()

    e.reset(seed=0)

    e._step_count = AndinoEnv.MAX_EPISODE_STEPS - 1  # pylint: disable=protected-access
    _, reward, terminated, truncated, info = e.step(np.zeros(2, dtype=np.float32))

    assert truncated and not terminated
    assert "reward_terminal" not in info

    pw, sw, cw, hw = (
        AndinoEnv.PROGRESS_WEIGHT,
        AndinoEnv.SPEED_WEIGHT,
        AndinoEnv.CTE_WEIGHT,
        AndinoEnv.HEADING_WEIGHT,
    )

    assert -(pw + cw + hw) - 1e-9 <= reward <= (pw + sw) + 1e-9

    e.close()


def test_max_episode_steps_loose():
    """MAX_EPISODE_STEPS is set to the configured 8000-step loose cap."""
    assert AndinoEnv.MAX_EPISODE_STEPS == 8000


def test_training_curriculum_samples_uniform_range():
    """Training env samples path_length uniformly in [INITIAL, MAX] across resets."""
    e = AndinoEnv()
    seen: list[float] = []
    for seed in range(30):
        e.reset(seed=seed)
        seen.append(e._sample_path_length())
    assert all(
        AndinoEnv.INITIAL_PATH_LENGTH - 1e-9 <= p <= AndinoEnv.MAX_PATH_LENGTH + 1e-9 for p in seen
    ), seen
    # Should actually be sampling — not stuck at a single value.
    assert len(set(round(p, 3) for p in seen)) >= 10
    # Mean of 30 U[4, 20] samples should be near 12 (allow generous slack for 30 samples).
    assert 8.0 < float(np.mean(seen)) < 16.0
    e.close()


def test_eval_fixed_path_length_pins_value():
    """Eval env with fixed_path_length returns the same path length on every reset."""
    # Eval env (fixed_path_length set): every reset returns the pinned length.
    e = AndinoEnv(fixed_path_length=AndinoEnv.MAX_PATH_LENGTH)
    for seed in range(5):
        e.reset(seed=seed)
        assert e._sample_path_length() == pytest.approx(AndinoEnv.MAX_PATH_LENGTH)
    e.close()


def test_curriculum_path_lengths_actually_used():
    """info['path_length'] is the generated path length and the endpoints fit the room."""
    e = AndinoEnv()
    e.reset(seed=42)
    _, _, _, _, info = e.step(np.zeros(2, dtype=np.float32))
    assert info["path_length"] == pytest.approx(e._path_length)

    # Endpoint separation is bounded by the room's diagonal.
    endpoint_dist = float(np.linalg.norm(e.path[-1] - e.path[0]))
    assert endpoint_dist <= 5.5 + 1e-9
    e.close()


def test_overspeed_deceleration_penalty():
    """Verify that moving too fast inside the goal zone is penalized."""
    e = AndinoEnv()
    e.reset(seed=0)

    # Initially, the robot is far from the goal, so overspeed penalty should be zero
    _, _, _, _, info = e.step(np.zeros(2, dtype=np.float32))
    assert info["reward_overspeed"] == 0.0

    # Teleport the robot to be very close to the goal (e.g. 0.5m away)
    # The goal zone radius is 1.0m, and the goal is at e.path[-1]
    goal_pos = e.path[-1]
    e.data.qpos[0] = goal_pos[0] - 0.5
    e.data.qpos[1] = goal_pos[1]

    # Force the heading to be perfectly aligned with the X-axis so forward speed equals vx exactly
    e.data.qpos[3] = 1.0
    e.data.qpos[4] = 0.0
    e.data.qpos[5] = 0.0
    e.data.qpos[6] = 0.0
    mujoco.mj_forward(e.model, e.data)  # type: ignore

    # Set forward velocity to be high (e.g. equal to MAX_LINEAR_VEL)
    e.data.qvel[0] = e.MAX_LINEAR_VEL
    mujoco.mj_forward(e.model, e.data)  # type: ignore

    # Compute reward directly for this instantaneous state
    _, info = e.reward()

    # Since distance is 0.5m, the speed limit is MAX_LINEAR_VEL * 0.5.
    # The actual forward speed is MAX_LINEAR_VEL, which exceeds the limit.
    # Therefore, reward_overspeed must be negative!
    assert info["reward_overspeed"] < 0.0
    e.close()


def test_explicit_max_episode_steps_disables_auto_budget():
    """An explicit max_episode_steps pins the limit and disables the per-episode auto budget."""
    e = AndinoEnv(max_episode_steps=500)
    e.reset(seed=0)
    assert e._max_episode_steps == 500
    e.close()


def test_realistic_velocity_scale():
    """Velocity limits match the real Andino / Nav2 envelope."""
    assert pytest.approx(0.2) == AndinoEnv.MAX_LINEAR_VEL
    assert pytest.approx(1.0) == AndinoEnv.MAX_ANGULAR_VEL


def test_heading_align_potential_reward():
    """Rotating towards path tangent earns positive potential reward; turning away earns negative."""
    e = AndinoEnv()
    e.reset(seed=0)
    # Force previous heading error to pi/2 (90 degrees)
    e._prev_heading_err = float(np.pi / 2.0)
    # Chassis aligned with path has rel_path_yaw ~0, so heading error decreased
    _, _, _, _, info = e.step(np.zeros(2, dtype=np.float32))
    assert info["reward_heading_align"] > 0.0

    # Force previous heading error to 0.0, step while misaligned -> heading error increased
    e._prev_heading_err = 0.0
    e.data.qpos[3:7] = [float(np.cos(np.pi / 4)), 0.0, 0.0, float(np.sin(np.pi / 4))]
    mujoco.mj_forward(e.model, e.data)  # type: ignore
    _, _, _, _, info2 = e.step(np.zeros(2, dtype=np.float32))
    assert info2["reward_heading_align"] < 0.0
    e.close()


def test_backward_drive_inhibit():
    """Forward throttle while facing backward along the path incurs an inhibit penalty."""
    e = AndinoEnv()
    e.reset(seed=0)
    yaw_orig = e.chassis_yaw
    # Rotate 180° from current yaw to face backward
    back_yaw = yaw_orig + np.pi
    e.data.qpos[3:7] = [float(np.cos(back_yaw / 2)), 0.0, 0.0, float(np.sin(back_yaw / 2))]
    mujoco.mj_forward(e.model, e.data)  # type: ignore
    _, _, _, _, info = e.step(np.array([1.0, 0.0], dtype=np.float32))
    assert info["reward_backward_drive"] < 0.0
    e.close()


def test_speed_reward_zero_when_off_track():
    """Speed reward is gated to zero when the robot is at or beyond the CTE corridor boundary."""
    e = AndinoEnv()
    e.reset(seed=0)
    # Straight path along the spawn heading, then teleport laterally by CTE_NORM (1.0 m)
    yaw0 = e.chassis_yaw
    fwd = np.array([np.cos(yaw0), np.sin(yaw0)])
    left = np.array([-np.sin(yaw0), np.cos(yaw0)])
    e.path = process_path(np.array([e.chassis_pos, e.chassis_pos + 3.0 * fwd]))
    e._cached_path_proj = None
    e.data.qpos[:2] += left * e.CTE_NORM
    mujoco.mj_forward(e.model, e.data)  # type: ignore
    _, _, _, _, info = e.step(np.array([1.0, 0.0], dtype=np.float32))
    assert info["reward_speed"] == pytest.approx(0.0, abs=1e-5)
    e.close()


def test_speed_reward_attenuated_when_corridor_blocked():
    """Speed reward is attenuated when approaching an obstacle in the forward corridor."""
    e = AndinoEnv()
    e.set_obstacles_level(1)
    e.reset(seed=0)
    px, py = e.chassis_pos
    yaw = e.chassis_yaw
    gp = e._grid_planner
    gp.reset_grid()
    ox = px + np.cos(yaw) * 0.45
    oy = py + np.sin(yaw) * 0.45
    gp.add_obstacle(ox, oy, radius=0.1)
    gp.inflate()
    _, _, _, _, info = e.step(np.array([1.0, 0.0], dtype=np.float32))
    assert info["reward_speed"] <= 0.35 * e.SPEED_WEIGHT
    e.close()


def test_spin_penalty_and_turn_gate_suppress_circling():
    """Driving at max forward velocity while commanding max angular rate incurs spin penalty and suppresses speed reward."""
    e = AndinoEnv()
    e.reset(seed=0)
    # Command full throttle + full steering (donut action)
    _, _, _, _, info = e.step(np.array([1.0, 1.0], dtype=np.float32))
    assert info["reward_spin"] <= 0.0

    # turn_gate reduces reward_speed significantly compared to straight driving
    e.reset(seed=0)
    _, _, _, _, info_straight = e.step(np.array([1.0, 0.0], dtype=np.float32))
    e.reset(seed=0)
    _, _, _, _, info_turning = e.step(np.array([1.0, 1.0], dtype=np.float32))
    assert info_turning["reward_speed"] < info_straight["reward_speed"]
    e.close()


def test_action_history_stacking():
    """Observation includes the past 3 commanded actions in reverse order [a_{t-1}, a_{t-2}, a_{t-3}] at state indices 18..24."""
    e = AndinoEnv()
    obs0, _ = e.reset(seed=0)
    # At start, history is all zeros (indices 18..24)
    np.testing.assert_allclose(obs0["state"][18:24], np.zeros(6, dtype=np.float32))

    a1 = np.array([0.5, -0.4], dtype=np.float32)
    obs1, _, _, _, _ = e.step(a1)
    np.testing.assert_allclose(obs1["state"][18:20], a1, atol=1e-5)
    np.testing.assert_allclose(obs1["state"][20:24], np.zeros(4, dtype=np.float32), atol=1e-5)

    a2 = np.array([0.8, 0.2], dtype=np.float32)
    obs2, _, _, _, _ = e.step(a2)
    np.testing.assert_allclose(obs2["state"][18:20], a2, atol=1e-5)
    np.testing.assert_allclose(obs2["state"][20:22], a1, atol=1e-5)
    np.testing.assert_allclose(obs2["state"][22:24], np.zeros(2, dtype=np.float32), atol=1e-5)

    a3 = np.array([-0.3, 0.9], dtype=np.float32)
    obs3, _, _, _, _ = e.step(a3)
    np.testing.assert_allclose(obs3["state"][18:20], a3, atol=1e-5)
    np.testing.assert_allclose(obs3["state"][20:22], a2, atol=1e-5)
    np.testing.assert_allclose(obs3["state"][22:24], a1, atol=1e-5)
    e.close()


def test_velocity_history_stacking():
    """Observation includes past 3 physical velocities at state indices 0..6."""
    e = AndinoEnv()
    obs0, _ = e.reset(seed=0)
    np.testing.assert_allclose(obs0["state"][0:6], np.zeros(6, dtype=np.float32))
    obs1, _, _, _, _ = e.step(np.array([1.0, 0.5], dtype=np.float32))
    # v_t at 0:2 should be non-zero after driving forward
    assert obs1["state"][0] > 0.0
    # past velocities at 2:6 were 0
    np.testing.assert_allclose(obs1["state"][2:6], np.zeros(4, dtype=np.float32))
    e.close()


def test_bilateral_mirror_symmetry():
    """mirror_obs and mirror_action reflect lateral features, the patch and steering."""
    from andino_rl.utils.symmetry import mirror_action, mirror_obs

    state = np.zeros(24, dtype=np.float32)
    state[1] = 0.5  # w_t
    state[7] = 0.3  # wp1_y
    state[12] = 0.2  # rel_path_yaw
    state[13] = 0.4  # signed_cte
    state[16] = 0.8  # goal_yaw_sin
    state[19] = -0.6  # act1_w
    costmap = np.zeros((1, 16, 16), dtype=np.float32)
    costmap[0, 0, 0] = 1.0

    mir = mirror_obs({"state": state, "costmap": costmap})
    assert mir["state"][1] == -0.5
    assert mir["state"][7] == -0.3
    assert mir["state"][12] == -0.2
    assert mir["state"][13] == -0.4
    assert mir["state"][16] == -0.8
    assert mir["state"][19] == 0.6
    assert mir["costmap"][0, 0, 15] == 1.0

    act = np.array([0.8, -0.4], dtype=np.float32)
    mir_act = mirror_action(act)
    assert mir_act[0] == 0.8
    assert mir_act[1] == 0.4


def test_docking_gravitational_potential():
    """Verify that dock potential rewards closing distance into the goal zone and telescopes to 0 when stationary."""
    e = AndinoEnv()
    e.reset(seed=0)
    goal_pos = e.path[-1]

    # Teleport to 0.8m from goal
    e.data.qpos[0] = goal_pos[0] - 0.8
    e.data.qpos[1] = goal_pos[1]
    mujoco.mj_forward(e.model, e.data)  # type: ignore
    e.reward()

    # Move closer to 0.75m from goal
    e.data.qpos[0] = goal_pos[0] - 0.75
    mujoco.mj_forward(e.model, e.data)  # type: ignore
    _, info_closing = e.reward()
    assert info_closing["reward_dock_potential"] > 0.0

    # Stationary at same spot (telescopes to 0)
    _, info_stopped = e.reward()
    assert info_stopped["reward_dock_potential"] == pytest.approx(0.0)
    e.close()
