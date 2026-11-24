# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Repo-relative path helpers."""

from __future__ import annotations

import os
from pathlib import Path

TRAINING_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = TRAINING_ROOT.parent
RUNS_DIR = TRAINING_ROOT / "runs"
CONFIGS_DIR = TRAINING_ROOT / "configs"
DEFAULT_ANDINO_MUJOCO_DIR = (
    REPO_ROOT.parent / "andino_mujoco" / "andino_mujoco" / "andino_mujoco_description"
)


def andino_mujoco_dir() -> Path:
    """Return the andino_mujoco_description directory (``ANDINO_MUJOCO_DIR`` or the sibling checkout)."""
    env = os.environ.get("ANDINO_MUJOCO_DIR")
    path = Path(env) if env else DEFAULT_ANDINO_MUJOCO_DIR
    if not path.is_dir():
        raise RuntimeError(
            "andino_mujoco not found; run: vcs import src < "
            "src/andino_rl_controller/andino_rl_controller.repos, or set ANDINO_MUJOCO_DIR "
            f"(tried {path})"
        )
    return path
