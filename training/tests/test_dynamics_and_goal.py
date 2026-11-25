# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Goal-checker semantics, arrival bonus and observed-velocity randomization."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from andino_rl.envs import AndinoEnv

ZERO = np.zeros(2, dtype=np.float32)


def _place(env: AndinoEnv, xy, yaw: float, v_fwd: float = 0.0) -> None:
    env.data.qpos[:2] = xy
    env.data.qpos[3:7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
    env.data.qvel[:] = 0.0
    env.data.qvel[0:2] = v_fwd * np.cos(yaw), v_fwd * np.sin(yaw)
    mujoco.mj_forward(env.model, env.data)  # type: ignore # pylint: disable=no-member


def _point_before_goal(env: AndinoEnv, dist: float) -> np.ndarray:
    d = np.linalg.norm(env.path - env.path[-1], axis=1)
    return env.path[int(np.argmax(d <= dist))]


def test_dr_constants():
    """Randomization ranges cover the deployed velocity smoother limits."""
    assert AndinoEnv.ACT_DV_MAX_RANGE == (0.03, 0.15)
    assert AndinoEnv.ACT_DW_MAX_RANGE == (0.06, 0.25)
    assert AndinoEnv.OBS_VEL_LAG_MAX == 2
    assert AndinoEnv.OBS_VEL_NOISE_STD == 0.02


def test_goal_checker_latches_xy(env):
    """Like Nav2's stateful SimpleGoalChecker: xy latches, then only yaw is checked."""
    env.set_goal_tolerances(0.3, 0.3)
    env.reset(seed=0)
    goal, gy = env.path[-1].copy(), env._goal_yaw
    far = _point_before_goal(env, 0.5)
    assert 0.4 < np.linalg.norm(far - goal) < 0.6

    # Without a latch, the right heading outside xy tolerance is not success.
    _place(env, far, gy)
    _, _, terminated, _, info = env.step(ZERO)
    assert not terminated and not info["reached_goal"]

    # Inside xy tolerance with a large yaw error: latch, not reached.
    _place(env, goal, gy + 1.0)
    _, _, terminated, _, info = env.step(ZERO)
    assert not terminated and not info["reached_goal"]

    # Drift out of xy tolerance while still misaligned: not reached.
    _place(env, far, gy + 0.8)
    _, _, terminated, _, info = env.step(ZERO)
    assert not terminated and not info["reached_goal"]

    # Yaw comes within tolerance while outside xy tolerance: reached (latch held).
    _place(env, far, gy)
    _, _, terminated, _, info = env.step(ZERO)
    assert terminated and info["reached_goal"] and info["term_reason"] == "goal"


def test_goal_latch_resets_on_new_episode(env):
    """The xy latch does not carry over into the next episode."""
    env.set_goal_tolerances(0.3, 0.3)
    env.reset(seed=0)
    _place(env, env.path[-1], env._goal_yaw + 1.0)
    env.step(ZERO)
    assert env._goal_xy_latched

    env.reset(seed=1)
    assert not env._goal_xy_latched


def test_goal_latch_resets_on_replan(env):
    """A new plan resets the latch, as Nav2 does on setPlannerPath."""
    env.reset(seed=0)
    env._goal_xy_latched = True
    env._replan_path()
    assert not env._goal_xy_latched


def test_goal_reached_without_stopping(env):
    """Inside both tolerances while moving at 0.15 m/s is success on that step."""
    env.set_goal_tolerances(0.3, 0.3)
    env.reset(seed=0)
    gy = env._goal_yaw
    _place(env, env.path[-1] - 0.6 * np.array([np.cos(gy), np.sin(gy)]), gy)
    for _ in range(100):
        _, _, terminated, truncated, info = env.step(np.array([0.75, 0.0], dtype=np.float32))
        if terminated or truncated:
            break
    assert terminated and info["reached_goal"]
    assert env.curr_dist_goal > 0.25
    assert abs(env._forward_speed) > 0.14
    assert info["reward_terminal_goal"] == pytest.approx(
        env._terminal_goal_bonus(env._forward_speed, float(env.data.qvel[5]))
    )
    assert info["reward_terminal_goal"] < 0.7 * AndinoEnv.TERMINAL_GOAL_BONUS


def test_arrival_bonus_lower_when_fast(env):
    """The terminal bonus drops by 75% at full linear or angular speed, whole at standstill."""
    bonus = env._terminal_goal_bonus
    full = AndinoEnv.TERMINAL_GOAL_BONUS
    v_max, w_max = AndinoEnv.MAX_LINEAR_VEL, AndinoEnv.MAX_ANGULAR_VEL
    assert AndinoEnv.ARRIVAL_SPEED_DISCOUNT == 0.75
    assert bonus(0.0, 0.0) == full
    assert bonus(v_max, 0.0) == pytest.approx(0.25 * full)
    assert bonus(-v_max, 0.0) == pytest.approx(0.25 * full)
    assert bonus(0.0, w_max) == pytest.approx(0.25 * full)
    assert bonus(0.0, -w_max) == pytest.approx(0.25 * full)
    assert bonus(0.0, 0.4 * w_max) == pytest.approx((1.0 - 0.75 * 0.4) * full)
    assert bonus(0.5 * v_max, 0.8 * w_max) == pytest.approx((1.0 - 0.75 * 0.8) * full)
    assert bonus(0.8 * v_max, 0.5 * w_max) == pytest.approx((1.0 - 0.75 * 0.8) * full)
    assert bonus(2.5 * v_max, 3.0 * w_max) == pytest.approx(0.25 * full)


def test_goal_zone_smoothness_penalty_multiplier(env):
    """Inside the goal zone the same action change costs 10x the outside-zone penalty."""
    assert AndinoEnv.GOAL_ZONE_SMOOTH_MULT == 10.0
    action = np.array([0.4, -0.6], dtype=np.float32)
    penalties = []
    for dist in (0.3, 2.0 * AndinoEnv.GOAL_ZONE_RADIUS):
        env.reset(seed=0)
        env.set_smoothness_weight(0.03)
        gy = env._goal_yaw
        _place(env, env.path[-1] - dist * np.array([np.cos(gy), np.sin(gy)]), gy)
        assert (env.curr_dist_goal < AndinoEnv.GOAL_ZONE_RADIUS) == (dist < 1.0)
        env._last_action = ZERO.copy()
        _, _, _, _, info = env.step(action)
        penalties.append(info["reward_smoothness"])
    inside, outside = penalties[0], penalties[1]
    assert outside == pytest.approx(-0.03 * float(np.mean(np.abs(action))))
    assert inside == pytest.approx(10.0 * outside)


def test_goal_hold_inside_both_tolerances(env):
    """Goal-hold shaping pays inside the pose box regardless of speed or latch."""
    env.set_goal_tolerances(0.3, 0.3)
    env.reset(seed=0)
    _place(env, env.path[-1], env._goal_yaw, v_fwd=0.15)
    _, _, _, _, info = env.step(np.array([0.75, 0.0], dtype=np.float32))
    assert abs(env._forward_speed) > 0.05
    assert info["reward_goal_hold"] == AndinoEnv.GOAL_HOLD_WEIGHT


def test_observed_velocity_lag():
    """With DR on and lag 2, the newest vel-history entry is the measured velocity 2 steps ago."""
    e = AndinoEnv(actuation_dr=True)
    try:
        e.reset(seed=0)
        e._obs_vel_lag = 2
        measured, observed = [], []
        for _ in range(10):
            obs, _, terminated, _, _ = e.step(np.array([1.0, 0.5], dtype=np.float32))
            assert not terminated
            measured.append(
                [e._forward_speed / e.MAX_LINEAR_VEL, e.data.qvel[5] / e.MAX_ANGULAR_VEL]
            )
            observed.append(obs["state"][:2].copy())
        measured, observed = np.array(measured), np.array(observed)
        tol = 5.0 * AndinoEnv.OBS_VEL_NOISE_STD
        np.testing.assert_allclose(observed[:2], 0.0, atol=tol)
        np.testing.assert_allclose(observed[2:], np.clip(measured[:-2], -1, 1), atol=tol)
        assert np.max(np.abs(measured[2:] - measured[:-2])) > 3 * tol
    finally:
        e.close()


def test_observed_velocity_exact_without_dr(env):
    """Without actuation DR the observed velocity is the current measurement."""
    env.reset(seed=0)
    for _ in range(5):
        obs, *_ = env.step(np.array([1.0, 0.5], dtype=np.float32))
    v = env._forward_speed / env.MAX_LINEAR_VEL
    w = env.data.qvel[5] / env.MAX_ANGULAR_VEL
    np.testing.assert_allclose(obs["state"][:2], np.clip([v, w], -1, 1), atol=1e-6)


def test_velocity_history_clipped(env, monkeypatch):
    """Velocity-history entries stay within [-1, 1] even when measurements exceed the limits."""
    env.reset(seed=0)
    monkeypatch.setattr(AndinoEnv, "_forward_speed", property(lambda _self: -0.5))
    for _ in range(3):
        obs, *_ = env.step(np.array([1.0, 1.0], dtype=np.float32))
    assert np.all(np.abs(obs["state"][:6]) <= 1.0)
    np.testing.assert_array_equal(obs["state"][0:6:2], -1.0)


def test_observed_velocity_lag_scaled_by_intensity():
    """At half DR intensity the observation sits halfway between now and L steps ago."""
    e = AndinoEnv(actuation_dr=True, actuation_dr_from_level=0, actuation_dr_full_level=2)
    try:
        e.set_curriculum_level(1)
        assert e._act_intensity == 0.5
        e.reset(seed=0)
        e._obs_vel_lag = 2
        measured, observed = [], []
        for _ in range(10):
            obs, _, terminated, _, _ = e.step(np.array([1.0, 0.5], dtype=np.float32))
            assert not terminated
            measured.append(
                [e._forward_speed / e.MAX_LINEAR_VEL, e.data.qvel[5] / e.MAX_ANGULAR_VEL]
            )
            observed.append(obs["state"][:2].copy())
        measured, observed = np.array(measured), np.array(observed)
        tol = 5.0 * 0.5 * AndinoEnv.OBS_VEL_NOISE_STD
        expected = measured[2:] + 0.5 * (measured[:-2] - measured[2:])
        np.testing.assert_allclose(observed[2:], np.clip(expected, -1, 1), atol=tol)
        assert np.max(np.abs(measured[2:] - measured[:-2])) > 6 * tol
    finally:
        e.close()


def test_observed_velocity_lag_sampled_in_range():
    """The per-episode lag is drawn from [0, OBS_VEL_LAG_MAX]."""
    e = AndinoEnv(actuation_dr=True)
    try:
        lags = set()
        for seed in range(30):
            e.reset(seed=seed)
            lags.add(e._obs_vel_lag)
        assert lags == set(range(AndinoEnv.OBS_VEL_LAG_MAX + 1))
    finally:
        e.close()


def _step_on_replan_tick(env: AndinoEnv):
    env._step_count = env._replan_period - 1
    return env.step(ZERO)


def test_replan_tick_resets_latch_in_goal_zone(replan_env):
    """A replan tick inside the goal zone resets the latch, as Nav2 does on each new path."""
    e = replan_env
    goal, gy = e.path[-1].copy(), e._goal_yaw
    _place(e, goal, gy + 1.0)
    e.step(ZERO)
    assert e._goal_xy_latched

    _place(e, _point_before_goal(e, 0.5), gy)
    _, _, terminated, _, info = _step_on_replan_tick(e)
    assert e.curr_dist_goal < AndinoEnv.GOAL_ZONE_RADIUS
    assert not terminated and not info["reached_goal"]
    assert not e._goal_xy_latched


def test_replan_tick_relatches_inside_tolerance(replan_env):
    """Staying inside xy tolerance, the latch is re-set on the same check, so success holds."""
    e = replan_env
    goal, gy = e.path[-1].copy(), e._goal_yaw
    _place(e, goal, gy + 1.0)
    e.step(ZERO)
    assert e._goal_xy_latched

    _place(e, goal, gy)
    _, _, terminated, _, info = _step_on_replan_tick(e)
    assert terminated and info["reached_goal"]


def test_failed_replan_keeps_latch(env, monkeypatch):
    """No new plan means no goal-checker reset."""
    env.reset(seed=0)
    env._goal_xy_latched = True
    monkeypatch.setattr(env, "_plan", lambda *_args: None)
    env._replan_path()
    assert env._goal_xy_latched


def _wheel_ctrl(env: AndinoEnv, action: np.ndarray) -> np.ndarray:
    v = float(action[0]) * env.MAX_LINEAR_VEL
    w = float(action[1]) * env.MAX_ANGULAR_VEL
    return np.array(
        [
            (v + w * env.BASELINE / 2.0) / env.WHEEL_RADIUS,
            (v - w * env.BASELINE / 2.0) / env.WHEEL_RADIUS,
        ]
    )


def test_act_dr_off_episodes(monkeypatch):
    """With actuation DR on, ~ACT_DR_OFF_PROB of episodes run unperturbed (raw action, exact vel)."""
    assert AndinoEnv.ACT_DR_OFF_PROB == 0.25
    e = AndinoEnv(actuation_dr=True)
    ctrls = []
    orig_do_simulation = e.do_simulation
    monkeypatch.setattr(
        e,
        "do_simulation",
        lambda ctrl, n: (ctrls.append(np.array(ctrl)), orig_do_simulation(ctrl, n))[1],
    )
    action = np.array([1.0, 0.5], dtype=np.float32)
    n_episodes, n_off = 300, 0
    try:
        for seed in range(n_episodes):
            e.reset(seed=seed)
            ctrls.clear()
            raw = True
            for _ in range(3):
                obs, _, terminated, _, _ = e.step(action)
                assert not terminated
                raw &= bool(np.array_equal(ctrls[-1], _wheel_ctrl(e, action)))
            if not raw:
                continue
            n_off += 1
            v = e._forward_speed / e.MAX_LINEAR_VEL
            w = e.data.qvel[5] / e.MAX_ANGULAR_VEL
            np.testing.assert_allclose(obs["state"][:2], np.clip([v, w], -1, 1), atol=1e-6)
        assert abs(n_off / n_episodes - AndinoEnv.ACT_DR_OFF_PROB) <= 0.07
    finally:
        e.close()


def test_act_dr_off_draw_reproducible():
    """The per-episode DR-off draw is deterministic under seeding."""
    e = AndinoEnv(actuation_dr=True)
    try:
        lags = []
        for _ in range(2):
            run = []
            for seed in range(20):
                e.reset(seed=seed)
                run.append((e._act_latency, e._obs_vel_lag, tuple(e._act_scale)))
            lags.append(run)
        assert lags[0] == lags[1]
        assert (0, 0, (1.0, 1.0)) in lags[0]
    finally:
        e.close()


class _RngSpy:
    """Delegate to a numpy Generator and record the method names called on it."""

    def __init__(self, rng):
        self._rng = rng
        self.calls: list[str] = []

    def __getattr__(self, name):
        attr = getattr(self._rng, name)
        if callable(attr):

            def wrapper(*args, **kwargs):
                self.calls.append(name)
                return attr(*args, **kwargs)

            return wrapper
        return attr


@pytest.mark.parametrize("actuation_dr", [False, True])
def test_act_dr_off_draw_only_when_dr_enabled(actuation_dr):
    """No DR-off draw is made when actuation DR is disabled, so DR-off seeding is unchanged."""
    e = AndinoEnv(actuation_dr=actuation_dr)
    try:
        e.reset(seed=0)
        spy = _RngSpy(e.np_random)
        e._np_random = spy
        e.reset()
        assert spy.calls.count("random") == (1 if actuation_dr else 0)
    finally:
        e.close()


def test_angular_limit_constants():
    """Angular speed-limit constants match the spec."""
    assert AndinoEnv.ANG_OVERSPEED_WEIGHT == 3.0
    assert AndinoEnv.YAW_SETTLE_GAIN == 1.0


def test_angular_limit_zero_within_limit(env):
    """Turning slower than gain * |yaw_err| is free, for either sign."""
    assert env._angular_overspeed_penalty(0.25, 0.3, 0.2) == 0.0
    assert env._angular_overspeed_penalty(-0.25, -0.3, 0.2) == 0.0


def test_angular_limit_penalizes_spin_near_goal(env):
    """Spinning above the yaw-error-scaled limit near the goal is penalized."""
    got = env._angular_overspeed_penalty(0.9, 0.29, 0.25)
    assert got == pytest.approx(-3.0 * 0.75 * (0.9 - 0.29) / 1.0)


def test_angular_limit_off_outside_goal_zone(env):
    """No angular limit outside the goal zone."""
    assert env._angular_overspeed_penalty(1.0, 0.0, 1.5) == 0.0


def test_angular_limit_in_step_info(env):
    """The step info reports the new reward component."""
    env.reset(seed=0)
    _, _, _, _, info = env.step(ZERO)
    assert "reward_ang_overspeed" in info
