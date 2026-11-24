# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""SB3 callback: deterministic eval rollouts and trajectory render on a background thread.

Only one eval runs at a time; a due eval is skipped while the previous one is in flight.
"""

from __future__ import annotations

import contextlib
import copy
import os
import threading
from pathlib import Path
from typing import cast

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from andino_rl.envs.andino_nav_env import AndinoEnv
from andino_rl.utils.plotting import plot_trajectory

_CURRICULUM_ATTRS = (
    "_pos_tol",
    "_yaw_tol",
    "_dwell_steps",
    "_goal_yaw_range",
    "_max_path_length",
    "_spawn_offset",
    "_spawn_yaw",
    "_cte_terminate",
    "_obstacles_level",
    "_smoothness_weight",
    "_curriculum_level",
)


class ThreadedEvalCallback(BaseCallback):
    """Deterministic eval + trajectory render on a daemon thread; best-model save on main thread."""

    def __init__(
        self,
        env_kwargs: dict,
        run_dir: str | Path,
        eval_freq: int = 10_000,
        n_episodes: int = 5,
        deterministic: bool = True,
        best_model_save_path: str | Path | None = None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self._env_kwargs = dict(env_kwargs)
        self._run_dir = Path(run_dir)
        self._eval_freq = int(eval_freq)
        self._n_episodes = int(n_episodes)
        self._deterministic = bool(deterministic)
        self._best_model_save_path = (
            Path(best_model_save_path) if best_model_save_path is not None else None
        )
        self._last_eval = 0
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._pending: dict | None = None
        self._best_mean = -float("inf")

    def _on_step(self) -> bool:
        # The SB3 logger and model.save are only touched from the training thread.
        self._drain()

        due = self.num_timesteps - self._last_eval >= self._eval_freq
        busy = self._thread is not None and self._thread.is_alive()
        if due and busy:
            self._last_eval = self.num_timesteps
            if self.verbose:
                print("[eval] previous eval still running — skipping this one")
        elif due:
            self._last_eval = self.num_timesteps
            self._launch()
        return True

    def _read_curriculum(self) -> dict | None:
        """Snapshot the live curriculum settings from the training VecEnv (main thread only)."""
        if self.training_env is None:
            return None
        try:
            return {a: self.training_env.get_attr(a)[0] for a in _CURRICULUM_ATTRS}
        except Exception:
            return None

    def _launch(self) -> None:
        try:
            policy = copy.deepcopy(self.model.policy).to("cpu")
            policy.set_training_mode(False)
        except Exception as exc:  # pragma: no cover - falls back to a synchronous eval
            if self.verbose:
                print(f"[eval] policy snapshot failed ({exc}); running eval synchronously")
            self._pending = self._evaluate(self.model.policy, self._read_curriculum())
            return

        curriculum = self._read_curriculum()
        ts = int(self.num_timesteps)
        self._thread = threading.Thread(
            target=self._worker, args=(policy, curriculum, ts), daemon=True
        )
        self._thread.start()

    def _worker(self, policy, curriculum: dict | None, ts: int) -> None:
        try:
            results = self._evaluate(policy, curriculum, ts=ts)
        except Exception as exc:  # pragma: no cover
            results = {"error": str(exc)}
        with self._lock:
            self._pending = results

    def _evaluate(self, policy, curriculum: dict | None, ts: int | None = None) -> dict:
        """Run the curriculum-matched eval plus an obstacle-free ``*_clean`` pass."""
        ts = self.num_timesteps if ts is None else ts
        primary = self._rollout(policy, curriculum, ts, obstacles_override=None, capture_traj=True)
        clean = self._rollout(policy, curriculum, ts, obstacles_override=0, capture_traj=False)
        return {
            **primary,
            "success_rate_clean": clean["success_rate"],
            "mean_progress_clean": clean["mean_progress"],
            "timeout_rate_clean": clean["timeout_rate"],
            "off_track_rate_clean": clean["off_track_rate"],
            "mean_reward_clean": clean["mean_reward"],
        }

    def _rollout(
        self,
        policy,
        curriculum: dict | None,
        ts: int,
        obstacles_override: int | None = None,
        capture_traj: bool = False,
    ) -> dict:
        """Build an env, sync the curriculum, run ``n_episodes`` rollouts and return metrics."""
        env = AndinoEnv(**self._env_kwargs)
        raw = cast(AndinoEnv, env.unwrapped)
        if curriculum is not None:
            with contextlib.suppress(Exception):
                raw.set_goal_tolerances(
                    curriculum["_pos_tol"], curriculum["_yaw_tol"], curriculum["_dwell_steps"]
                )
                raw.set_goal_yaw_range(curriculum["_goal_yaw_range"])
                raw.set_max_path_length(curriculum["_max_path_length"])
                raw.set_spawn_offset(curriculum["_spawn_offset"])
                raw.set_spawn_yaw(curriculum["_spawn_yaw"])
                raw.set_cte_terminate(curriculum["_cte_terminate"])
                raw.set_obstacles_level(curriculum["_obstacles_level"])
                raw.set_smoothness_weight(curriculum["_smoothness_weight"])
                raw.set_curriculum_level(curriculum["_curriculum_level"])
        if obstacles_override is not None:
            with contextlib.suppress(Exception):
                raw.set_obstacles_level(obstacles_override)

        rewards, successes, progresses = [], [], []
        off_tracks, timeouts = [], []
        path_first = traj_first = speeds_first = omegas_first = None
        obs_positions_first = static_obstacles_first = None

        for ep in range(self._n_episodes):
            obs, _ = env.reset(seed=ts + ep)
            if ep == 0 and capture_traj:
                # Plot against the initial plan; replanning replaces raw.path during the episode.
                path_first = raw.path.copy()
            done = False
            ep_reward = 0.0
            traj, speeds, omegas = [], [], []
            info: dict = {}
            while not done:
                action, _ = policy.predict(obs, deterministic=self._deterministic)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += float(reward)
                done = terminated or truncated
                traj.append(raw.chassis_pos.copy())
                speeds.append(raw._forward_speed)
                omegas.append(float(raw.data.qvel[5]))
            rewards.append(ep_reward)
            term = info.get("term_reason")
            successes.append(1.0 if term == "goal" else 0.0)
            off_tracks.append(1.0 if term == "off_track" else 0.0)
            timeouts.append(1.0 if term == "timeout" else 0.0)
            progresses.append(float(info.get("progress_frac", 0.0)))
            if ep == 0 and capture_traj:
                traj_first = np.array(traj)
                speeds_first = np.array(speeds)
                omegas_first = np.array(omegas)
                obs_positions_first = list(getattr(raw, "obs_positions", []) or [])
                static_obstacles_first = list(getattr(raw, "_static_obstacles", []) or [])
        env.close()

        if path_first is not None and traj_first is not None and len(traj_first) > 0:
            with contextlib.suppress(Exception):
                plot_trajectory(
                    path_first,
                    traj_first,
                    self._run_dir / f"eval_traj_{ts:010d}.png",
                    f"eval @ {ts} steps",
                    obs_positions=obs_positions_first,
                    static_obstacles=static_obstacles_first,
                    speeds=speeds_first,
                    omegas=omegas_first,
                    max_linear_vel=getattr(raw, "MAX_LINEAR_VEL", 0.2),
                )

        return {
            "ts": ts,
            "mean_reward": float(np.mean(rewards)),
            "success_rate": float(np.mean(successes)),
            "off_track_rate": float(np.mean(off_tracks)),
            "timeout_rate": float(np.mean(timeouts)),
            "mean_progress": float(np.mean(progresses)),
        }

    def _drain(self) -> None:
        with self._lock:
            res, self._pending = self._pending, None
        if res is None:
            return
        if "error" in res:
            if self.verbose:
                print(f"[eval] background eval failed: {res['error']}")
            return
        self.logger.record("eval/mean_reward", res["mean_reward"])
        self.logger.record("eval/success_rate", res["success_rate"])
        self.logger.record("eval/off_track_rate", res["off_track_rate"])
        self.logger.record("eval/timeout_rate", res["timeout_rate"])
        self.logger.record("eval/mean_progress", res["mean_progress"])
        if "success_rate_clean" in res:
            self.logger.record("eval/success_rate_clean", res["success_rate_clean"])
            self.logger.record("eval/mean_progress_clean", res["mean_progress_clean"])
            self.logger.record("eval/timeout_rate_clean", res["timeout_rate_clean"])
            self.logger.record("eval/off_track_rate_clean", res["off_track_rate_clean"])
            self.logger.record("eval/mean_reward_clean", res["mean_reward_clean"])
        if self._best_model_save_path is not None and res["mean_reward"] > self._best_mean:
            self._best_mean = res["mean_reward"]
            self._best_model_save_path.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(Exception):
                self.model.save(self._best_model_save_path / "best_model")
