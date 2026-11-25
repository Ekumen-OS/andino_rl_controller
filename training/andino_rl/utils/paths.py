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
DEFAULT_ANDINO_MUJOCO_DIR = REPO_ROOT / "andino_mujoco_description"


def andino_mujoco_dir() -> Path:
    """Return the andino_mujoco_description directory (``ANDINO_MUJOCO_DIR`` or the one in this repository)."""
    env = os.environ.get("ANDINO_MUJOCO_DIR")
    path = Path(env) if env else DEFAULT_ANDINO_MUJOCO_DIR
    if not path.is_dir():
        raise RuntimeError(
            "andino_mujoco_description not found; it ships in this repository, or set "
            f"ANDINO_MUJOCO_DIR to its location (tried {path})"
        )
    return path
