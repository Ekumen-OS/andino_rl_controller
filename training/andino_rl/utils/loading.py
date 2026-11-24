# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Loading trained SB3 checkpoints."""

from __future__ import annotations

from pathlib import Path

from stable_baselines3 import SAC


def load_sb3_model(ckpt_path: str | Path, env=None, device: str = "cpu") -> SAC:
    """Load a SAC checkpoint."""
    return SAC.load(str(ckpt_path), env=env, device=device)
