# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""SAC trainer for AndinoEnv. See training/README.md for usage."""

from __future__ import annotations

import os

# Must be set before matplotlib / torch / BLAS extensions import.
os.environ.setdefault("MPLBACKEND", "Agg")
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import importlib
import shutil
import sys
from pathlib import Path

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from andino_rl.callbacks import (
    BackgroundEvalCallback,
    RewardComponentsCallback,
    ToleranceCurriculumCallback,
)
from andino_rl.envs import AndinoEnv
from andino_rl.scripts._config import load_config
from andino_rl.utils import SymmetricDictReplayBuffer, set_global_seed
from andino_rl.utils.paths import TRAINING_ROOT


def prepare_run_dir(run_dir: Path, overwrite: bool, resume_path: Path | None = None) -> None:
    """Create ``run_dir`` for a fresh run.

    Refuses a directory that already holds a model, a checkpoint (``*.zip``) or an eval plot, which
    comes long before the first checkpoint, unless ``overwrite`` is set. In that case the
    directory's contents are deleted first (refused if ``resume_path`` lies inside it).
    """
    if (
        overwrite
        and resume_path is not None
        and resume_path.resolve().is_relative_to(run_dir.resolve())
    ):
        raise ValueError(
            f"resume_from {resume_path} is inside {run_dir}, which --overwrite deletes."
        )
    if run_dir.exists():
        results = sorted(run_dir.rglob("*.zip")) + sorted(run_dir.glob("eval_traj_*.png"))
        if results and not overwrite:
            raise FileExistsError(
                f"{run_dir} already holds a training run ({results[0].relative_to(run_dir)}). "
                "Pick a new run_name, or pass --overwrite to delete the directory's contents."
            )
        if overwrite:
            for child in run_dir.iterdir():
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink()
    run_dir.mkdir(parents=True, exist_ok=True)


def _resume_path(cfg) -> Path | None:
    """Checkpoint named by the optional ``resume_from`` config key, relative to training/."""
    resume_from = getattr(cfg, "resume_from", None)
    if not resume_from:
        return None
    path = Path(resume_from)
    return path if path.is_absolute() else TRAINING_ROOT / path


def main() -> int:
    """Parse config, build environment and SAC, then run the SB3 training loop."""
    parser = argparse.ArgumentParser(description="Train SAC on AndinoEnv.")

    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--set",
        nargs="*",
        action="extend",
        default=[],
        help="dotted-key overrides, e.g. sac.learning_rate=1e-4 seed=7",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Open a live 3D MuJoCo viewer window for environment #0 during training.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the run directory's contents first if it already holds a run.",
    )

    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.set)
    set_global_seed(int(cfg.seed))

    log_root = Path(cfg.log_dir)
    if not log_root.is_absolute():
        log_root = TRAINING_ROOT / log_root

    run_dir = log_root / cfg.run_name

    resume_path = _resume_path(cfg)
    try:
        prepare_run_dir(run_dir, args.overwrite, resume_path)
    except (FileExistsError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    (run_dir / "config.yaml").write_text(cfg.to_yaml())

    env_kwargs = dict(cfg.env.kwargs.to_dict())
    n_envs = int(cfg.env.n_envs)
    vec_env_cls = DummyVecEnv if n_envs == 1 else SubprocVecEnv
    render_env0 = bool(args.render or getattr(cfg.env, "render", False))
    if render_env0:
        print("Live 3D MuJoCo viewer enabled on environment #0.")
    print(f"Training env: AndinoEnv x {n_envs} ({vec_env_cls.__name__})")

    def make_single_env(rank: int, seed_val: int):
        def _init():
            kwargs = dict(env_kwargs)
            if render_env0 and rank == 0:
                kwargs["live_render"] = True
            e = AndinoEnv(**kwargs)
            e.reset(seed=seed_val)
            return e

        return _init

    train_env = vec_env_cls([make_single_env(i, int(cfg.seed) + i) for i in range(n_envs)])

    sac_block = cfg.sac.to_dict()
    policy = sac_block.pop("policy")

    feat_cls = sac_block.get("policy_kwargs", {}).get("features_extractor_class")
    if isinstance(feat_cls, str):
        mod_name, cls_name = feat_cls.rsplit(".", 1)
        sac_block["policy_kwargs"]["features_extractor_class"] = getattr(
            importlib.import_module(mod_name), cls_name
        )

    requested_device = str(sac_block.get("device", "auto"))
    if requested_device != "cpu" and not torch.cuda.is_available():
        print(f"CUDA unavailable, using CPU (was {requested_device!r}).")
        sac_block["device"] = "cpu"

    # OMP_NUM_THREADS=1 above keeps env workers from oversubscribing; the learner needs more.
    if "cuda" not in str(sac_block.get("device", "auto")):
        cfg_threads = int(getattr(cfg, "torch_threads", 0) or 0)
        n_threads = cfg_threads if cfg_threads > 0 else min(8, (os.cpu_count() or 8))
        torch.set_num_threads(n_threads)
        print(f"torch intra-op threads set to {n_threads} for the learner.")

    if bool(sac_block.pop("symmetric_replay_buffer", True)):
        sac_block["replay_buffer_class"] = SymmetricDictReplayBuffer
        print("SymmetricDictReplayBuffer enabled (bilateral mirror augmentation).")

    model = SAC(
        policy, train_env, tensorboard_log=str(run_dir / "tb"), seed=int(cfg.seed), **sac_block
    )

    if torch.cuda.is_available() and "cuda" in str(model.device):
        torch.set_float32_matmul_precision("high")
        # Opt-in: torch.compile often re-traces on SB3's changing batch shapes.
        if bool(getattr(cfg, "compile", False)):
            try:
                model.actor = torch.compile(model.actor)
                model.critic = torch.compile(model.critic)
                model.critic_target = torch.compile(model.critic_target)
            except Exception as e:
                print(f"torch.compile failed: {e}")

    if resume_path is not None:
        print(f"Warm-starting from {resume_path}")
        model.set_parameters(str(resume_path), exact_match=False)

    callbacks = [
        BackgroundEvalCallback(
            env_kwargs=env_kwargs,
            run_dir=run_dir,
            eval_freq=int(cfg.eval.freq),
            n_episodes=int(cfg.eval.n_episodes),
            deterministic=bool(cfg.eval.deterministic),
            verbose=1,
        ),
        RewardComponentsCallback(),
        CheckpointCallback(
            save_freq=int(cfg.checkpoint.save_freq),
            save_path=str(run_dir / "ckpt"),
            name_prefix="sac_andino",
        ),
    ]

    curriculum = getattr(cfg, "curriculum", None)
    if curriculum is not None and bool(curriculum.enabled):
        callbacks.append(
            ToleranceCurriculumCallback(
                train_env,
                schedule=curriculum.schedule,
                success_threshold=float(curriculum.success_threshold),
                demote_threshold=float(curriculum.demote_threshold),
                window=int(curriculum.window),
                min_episodes_at_level=int(curriculum.min_episodes_at_level),
                start_level=int(getattr(curriculum, "start_level", 0) or 0),
                verbose=1,
            )
        )

    try:
        model.learn(total_timesteps=int(cfg.total_timesteps), callback=callbacks)
    except KeyboardInterrupt:
        print("Training interrupted, saving final model.")
    finally:
        model.save(run_dir / "final")
        train_env.close()

    print(f"Run artifacts in: {run_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
