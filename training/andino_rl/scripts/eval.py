# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Evaluate a saved checkpoint, writing trajectory.png and (optionally) rollout.mp4."""

from __future__ import annotations

import os

# Headless matplotlib must be selected before any pyplot import (here or via plotting helpers).
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import sys
from pathlib import Path
from typing import cast

import numpy as np
import yaml
from stable_baselines3.common.vec_env import DummyVecEnv

from andino_rl.envs import AndinoEnv
from andino_rl.utils.loading import load_sb3_model
from andino_rl.utils.plotting import plot_trajectory


def default_checkpoint(run_dir: Path) -> Path:
    """``final.zip``, or the newest checkpoint of a run that has not finished."""
    final = run_dir / "final.zip"
    if final.exists():
        return final
    return max((run_dir / "ckpt").glob("*.zip"), key=lambda p: p.stat().st_mtime, default=final)


# pylint: disable=too-many-statements
def main() -> int:
    """Parse args, run evaluation episodes, and write trajectory.png and optionally rollout.mp4."""
    parser = argparse.ArgumentParser(description="Evaluate a trained SB3 checkpoint.")

    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--render", action="store_true", help="render rgb_array and save mp4")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="path inside the run dir (default: final.zip, or the newest in ckpt/ without one)",
    )
    parser.add_argument(
        "--level",
        type=int,
        default=None,
        help="Curriculum level to evaluate (defaults to max level of the curriculum)",
    )

    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    if not run_dir.exists():
        print(f"run dir not found: {run_dir}", file=sys.stderr)

        return 1

    ckpt = run_dir / args.checkpoint if args.checkpoint else default_checkpoint(run_dir)
    if not ckpt.exists():
        print(f"no checkpoint at {ckpt}", file=sys.stderr)

        return 1

    print(f"Evaluating {ckpt}")
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    env_kwargs = dict(cfg["env"]["kwargs"])

    if args.render:
        env_kwargs.setdefault("render_mode", "rgb_array")

    inner = DummyVecEnv([lambda: AndinoEnv(**env_kwargs)])
    model = load_sb3_model(ckpt, env=inner)

    raw_env = inner.envs[0]
    raw = cast(AndinoEnv, raw_env.unwrapped)

    # Apply curriculum settings if enabled
    curriculum_cfg = cfg.get("curriculum", {}) if isinstance(cfg, dict) else {}
    if curriculum_cfg and curriculum_cfg.get("enabled", False):
        schedule = curriculum_cfg.get("schedule", [])
        if schedule:
            lvl = args.level if args.level is not None else (len(schedule) - 1)
            lvl = max(0, min(lvl, len(schedule) - 1))
            params = schedule[lvl]
            (pos, yaw, yaw_range, max_len, spawn_yaw, cte_term, obs_lvl, smooth_w) = params

            raw.set_goal_tolerances(pos, yaw)
            raw.set_goal_yaw_range(yaw_range)
            raw.set_max_path_length(max_len)
            raw.set_spawn_yaw(spawn_yaw)
            raw.set_cte_terminate(cte_term)
            raw.set_obstacles_level(obs_lvl)
            raw.set_smoothness_weight(smooth_w)
            raw.set_curriculum_level(lvl)
            print(f"Applied curriculum level {lvl} settings to evaluation environment.")
    else:
        if args.level is not None:
            raw.set_obstacles_level(args.level)
            raw.set_curriculum_level(args.level)
            print(f"Curriculum not configured, set obstacle level directly to {args.level}.")

    rewards, successes, progresses = [], [], []
    info: dict = {}
    for ep in range(args.episodes):
        obs, _ = raw_env.reset(seed=ep)
        done = False
        ep_reward = 0.0
        traj, frames = [], []
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, info = raw_env.step(action)
            ep_reward += float(r)
            done = terminated or truncated
            traj.append(raw.chassis_pos.copy())

            if args.render:
                frame = raw_env.render()
                if frame is not None:
                    frames.append(frame)

        rewards.append(ep_reward)
        successes.append(1.0 if info.get("term_reason") == "goal" else 0.0)
        progresses.append(float(info.get("progress_frac", 0.0)))

        if ep == 0:
            out_png = plot_trajectory(
                raw.path,
                np.asarray(traj),
                run_dir / "trajectory.png",
                f"{run_dir.name} — ep0 reward={ep_reward:.3f} progress={progresses[-1]:.0%}",
                obs_positions=getattr(raw, "obs_positions", None),
            )
            print(f"wrote {out_png}")

            if args.render and frames:
                try:
                    import imageio  # pylint: disable=import-outside-toplevel

                    out_mp4 = run_dir / "rollout.mp4"
                    imageio.mimsave(str(out_mp4), frames, fps=30)
                    print(f"wrote {out_mp4}")
                except Exception as e:
                    print(f"video save failed: {e}", file=sys.stderr)

    print(
        f"episodes={args.episodes} mean_reward={np.mean(rewards):.3f} "
        f"success_rate={np.mean(successes):.0%} mean_progress={np.mean(progresses):.0%}"
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
