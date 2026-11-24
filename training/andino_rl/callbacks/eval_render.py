# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""SB3 callback: deterministic eval episodes with a trajectory plot saved to disk."""

from __future__ import annotations

import contextlib
import os

os.environ.setdefault("MPLBACKEND", "Agg")

from pathlib import Path
from typing import cast

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from andino_rl.envs.andino_nav_env import AndinoEnv
from andino_rl.utils.plotting import plot_trajectory


class EvalRenderCallback(BaseCallback):
    """Run deterministic rollouts and save a trajectory PNG every eval_freq steps."""

    def __init__(
        self,
        env_kwargs: dict,
        run_dir: str | Path,
        eval_freq: int = 25_000,
        n_episodes: int = 3,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self._env_kwargs = dict(env_kwargs)
        self._run_dir = Path(run_dir)
        self._eval_freq = int(eval_freq)
        self._n_episodes = int(n_episodes)
        self._last_eval = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval < self._eval_freq:
            return True

        self._last_eval = self.num_timesteps
        self._run_eval()

        return True

    def _run_eval(self) -> None:
        env = AndinoEnv(**self._env_kwargs)
        raw = cast(AndinoEnv, env.unwrapped)

        # Mirror the curriculum state of the training env.
        if self.training_env is not None:
            try:
                curriculum_level = self.training_env.get_attr("_curriculum_level")[0]
                pos_tol = self.training_env.get_attr("_pos_tol")[0]
                yaw_tol = self.training_env.get_attr("_yaw_tol")[0]
                dwell_steps = self.training_env.get_attr("_dwell_steps")[0]
                goal_yaw_range = self.training_env.get_attr("_goal_yaw_range")[0]
                max_path_length = self.training_env.get_attr("_max_path_length")[0]
                spawn_offset = self.training_env.get_attr("_spawn_offset")[0]
                spawn_yaw = self.training_env.get_attr("_spawn_yaw")[0]
                cte_terminate = self.training_env.get_attr("_cte_terminate")[0]
                obstacles_level = self.training_env.get_attr("_obstacles_level")[0]
                smoothness_weight = self.training_env.get_attr("_smoothness_weight")[0]

                raw.set_goal_tolerances(pos_tol, yaw_tol, dwell_steps)
                raw.set_goal_yaw_range(goal_yaw_range)
                raw.set_max_path_length(max_path_length)
                raw.set_spawn_offset(spawn_offset)
                raw.set_spawn_yaw(spawn_yaw)
                raw.set_cte_terminate(cte_terminate)
                raw.set_obstacles_level(obstacles_level)
                raw.set_smoothness_weight(smoothness_weight)
                raw.set_curriculum_level(curriculum_level)
            except Exception:
                pass

        rewards, successes, progresses = [], [], []
        path_first: np.ndarray | None = None
        traj_first: np.ndarray | None = None
        obs_positions_first: list[tuple[float, float]] | None = None
        static_obstacles_first: list[tuple[float, float, float, float]] | None = None
        speeds_first: np.ndarray | None = None
        omegas_first: np.ndarray | None = None

        for ep in range(self._n_episodes):
            obs, _ = env.reset(seed=self.num_timesteps + ep)
            if ep == 0:
                # Plot against the initial plan; replanning replaces raw.path during the episode.
                path_first = raw.path.copy()
            done = False
            ep_reward = 0.0
            traj = []
            speeds = []
            omegas = []
            info: dict = {}

            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += float(reward)
                done = terminated or truncated
                traj.append(raw.chassis_pos.copy())
                speeds.append(raw._forward_speed)
                omegas.append(float(raw.data.qvel[5]))
            rewards.append(ep_reward)
            successes.append(1.0 if info.get("term_reason") == "goal" else 0.0)
            progresses.append(float(info.get("progress_frac", 0.0)))

            if ep == 0:
                traj_first = np.array(traj)
                speeds_first = np.array(speeds)
                omegas_first = np.array(omegas)
                obs_positions_first = (
                    list(raw.obs_positions)
                    if getattr(raw, "obs_positions", None) is not None
                    else None
                )
                static_obstacles_first = (
                    list(raw._static_obstacles)
                    if getattr(raw, "_static_obstacles", None) is not None
                    else None
                )

        env.close()

        self.logger.record("eval/mean_reward", float(np.mean(rewards)))
        self.logger.record("eval/success_rate", float(np.mean(successes)))
        self.logger.record("eval/mean_progress", float(np.mean(progresses)))

        if path_first is not None and traj_first is not None and len(traj_first) > 0:
            with contextlib.suppress(Exception):  # pragma: no cover
                max_linear_vel = getattr(raw, "MAX_LINEAR_VEL", 0.5)
                plot_trajectory(
                    path_first,
                    traj_first,
                    self._run_dir / f"eval_traj_{self.num_timesteps:010d}.png",
                    f"eval @ {self.num_timesteps} steps",
                    obs_positions=obs_positions_first,
                    static_obstacles=static_obstacles_first,
                    speeds=speeds_first,
                    omegas=omegas_first,
                    max_linear_vel=max_linear_vel,
                )
