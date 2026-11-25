# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the model path helpers."""

from andino_rl.utils.paths import REPO_ROOT, andino_mujoco_dir


def test_default_model_dir_is_in_repo(monkeypatch):
    """The default model directory is the vendored description package."""
    monkeypatch.delenv("ANDINO_MUJOCO_DIR", raising=False)
    assert andino_mujoco_dir() == REPO_ROOT / "andino_mujoco_description"
    assert (andino_mujoco_dir() / "mjcf" / "andino.xml").is_file()
