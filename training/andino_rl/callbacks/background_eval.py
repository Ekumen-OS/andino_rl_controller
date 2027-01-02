# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""SB3 callback: deterministic eval rollouts and trajectory render in a background process.

A thread would share the learner's GIL and slow training down. Only one eval runs at a time; a due
eval is skipped while the previous one is in flight.
"""

from __future__ import annotations

import contextlib
import io
import multiprocessing as mp
import os
import signal
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import cast

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from andino_rl.envs.andino_nav_env import AndinoEnv
from andino_rl.utils.plotting import plot_trajectory

_CURRICULUM_ATTRS = (
    "_pos_tol",
    "_yaw_tol",
    "_goal_yaw_range",
    "_max_path_length",
    "_spawn_yaw",
    "_cte_terminate",
    "_obstacles_level",
    "_smoothness_weight",
    "_curriculum_level",
)


@dataclass
class _Evaluator:
    """Deterministic eval rollouts and trajectory plot; pickled into the eval process."""

    env_kwargs: dict
    run_dir: Path
    n_episodes: int
    deterministic: bool

    def evaluate(self, policy, curriculum: dict | None, ts: int) -> dict:
        """Run the curriculum-matched eval plus an obstacle-free ``*_clean`` pass."""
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
        env = AndinoEnv(**self.env_kwargs)
        raw = cast(AndinoEnv, env.unwrapped)
        if curriculum is not None:
            with contextlib.suppress(Exception):
                raw.set_goal_tolerances(curriculum["_pos_tol"], curriculum["_yaw_tol"])
                raw.set_goal_yaw_range(curriculum["_goal_yaw_range"])
                raw.set_max_path_length(curriculum["_max_path_length"])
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

        for ep in range(self.n_episodes):
            obs, _ = env.reset(seed=ts + ep)
            if ep == 0 and capture_traj:
                # Plot against the initial plan; replanning replaces raw.path during the episode.
                path_first = raw.path.copy()
            done = False
            ep_reward = 0.0
            traj, speeds, omegas = [], [], []
            info: dict = {}
            while not done:
                action, _ = policy.predict(obs, deterministic=self.deterministic)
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
                    self.run_dir / f"eval_traj_{ts:010d}.png",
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


def _eval_worker(conn, evaluator: _Evaluator) -> None:
    """Serve ``(policy class, saved policy, curriculum, timestep)`` requests until killed."""
    # Ctrl-C reaches the whole process group; the trainer decides when this process stops.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)
    while True:
        try:
            policy_cls, saved, curriculum, ts = conn.recv()
        except EOFError:
            return
        try:
            policy = policy_cls.load(io.BytesIO(saved), device="cpu")
            policy.set_training_mode(False)
            results = evaluator.evaluate(policy, curriculum, ts)
        except Exception as exc:
            results = {"error": repr(exc)}
        conn.send(results)


class BackgroundEvalCallback(BaseCallback):
    """Deterministic eval + trajectory render in a daemon process; best-model save in the trainer."""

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
        self._evaluator = _Evaluator(
            dict(env_kwargs), Path(run_dir), int(n_episodes), bool(deterministic)
        )
        self._eval_freq = int(eval_freq)
        self._best_model_save_path = (
            Path(best_model_save_path) if best_model_save_path is not None else None
        )
        self._last_eval = 0
        self._process: BaseProcess | None = None
        self._conn: Connection | None = None
        self._busy = False
        self._best_mean = -float("inf")

    def _on_training_start(self) -> None:
        # Started ahead of the first eval, which would otherwise wait for its imports.
        self._start()

    def _on_step(self) -> bool:
        self._drain()

        if self.num_timesteps - self._last_eval >= self._eval_freq:
            self._last_eval = self.num_timesteps
            if not self._busy:
                self._launch()
            elif self.verbose:
                print("[eval] previous eval still running — skipping this one")
        return True

    def _on_training_end(self) -> None:
        self._stop()

    def _read_curriculum(self) -> dict | None:
        """Snapshot the live curriculum settings from the training VecEnv."""
        if self.training_env is None:
            return None
        try:
            return {a: self.training_env.get_attr(a)[0] for a in _CURRICULUM_ATTRS}
        except Exception:
            return None

    def _start(self) -> None:
        """Start the eval process."""
        # "spawn": a fork would copy the trainer's CUDA state and threads.
        ctx = mp.get_context("spawn")
        self._conn, child_conn = ctx.Pipe()
        self._process = ctx.Process(
            target=_eval_worker, args=(child_conn, self._evaluator), daemon=True
        )
        self._process.start()
        child_conn.close()

    def _launch(self) -> None:
        """Send the current policy and curriculum to the eval process, restarting it if it died."""
        saved = io.BytesIO()
        policy = self.model.policy
        policy.save(saved)
        try:
            if self._conn is None:
                self._start()
            assert self._conn is not None
            self._conn.send(
                (type(policy), saved.getvalue(), self._read_curriculum(), int(self.num_timesteps))
            )
        except OSError as exc:
            print(f"[eval] could not start the eval: {exc!r}")
            self._stop()
            return
        self._busy = True

    def _stop(self) -> None:
        """Kill the eval process, dropping any eval in flight."""
        if self._process is not None and self._process.pid is not None:
            self._process.kill()
            self._process.join()
        if self._conn is not None:
            self._conn.close()
        self._process = self._conn = None
        self._busy = False

    def _drain(self) -> None:
        """Log the finished eval, if any, and save the model when it is the best so far."""
        if not self._busy or self._conn is None or not self._conn.poll():
            return
        try:
            res = self._conn.recv()
        except (EOFError, OSError):
            print("[eval] the eval process died; the next eval starts a new one")
            self._stop()
            return
        self._busy = False
        if "error" in res:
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
