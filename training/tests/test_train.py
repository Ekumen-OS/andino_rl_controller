# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Run-directory handling of the training entry point."""

import sys

import pytest
import yaml

from andino_rl.scripts import train
from andino_rl.utils.paths import TRAINING_ROOT

SAC_CONFIG = TRAINING_ROOT / "configs" / "sac.yaml"


def _stale_run(run_dir):
    """Fill ``run_dir`` with a checkpoint and an eval plot."""
    (run_dir / "ckpt").mkdir(parents=True)
    (run_dir / "ckpt" / "sac_andino_1000_steps.zip").write_bytes(b"model")
    (run_dir / "eval_traj_0000001000.png").write_bytes(b"png")


def test_new_run_dir_is_created(tmp_path):
    """A missing run directory is created."""
    run_dir = tmp_path / "runs" / "fresh"
    train.prepare_run_dir(run_dir, overwrite=False)
    assert run_dir.is_dir()


def test_run_dir_without_model_is_reused(tmp_path):
    """A directory without a model or checkpoint is accepted as is."""
    (tmp_path / "config.yaml").write_text("seed: 1\n")
    train.prepare_run_dir(tmp_path, overwrite=False)
    assert (tmp_path / "config.yaml").exists()


def test_run_dir_with_model_is_refused(tmp_path):
    """A directory holding a checkpoint is refused and left untouched."""
    _stale_run(tmp_path)
    with pytest.raises(FileExistsError, match="--overwrite"):
        train.prepare_run_dir(tmp_path, overwrite=False)
    assert (tmp_path / "ckpt" / "sac_andino_1000_steps.zip").exists()


def test_overwrite_wipes_run_dir(tmp_path):
    """``--overwrite`` deletes everything in the run directory."""
    _stale_run(tmp_path)
    train.prepare_run_dir(tmp_path, overwrite=True)
    assert tmp_path.is_dir()
    assert not any(tmp_path.iterdir())


def test_overwrite_refuses_to_delete_resume_checkpoint(tmp_path):
    """``--overwrite`` never deletes the checkpoint the run warm-starts from."""
    _stale_run(tmp_path)
    resume = tmp_path / "ckpt" / "sac_andino_1000_steps.zip"
    with pytest.raises(ValueError, match="resume_from"):
        train.prepare_run_dir(tmp_path, overwrite=True, resume_path=resume)
    assert resume.exists()


def test_main_refuses_stale_run_before_training(tmp_path, monkeypatch, capsys):
    """``andino-train`` exits before writing anything into a used run directory."""
    _stale_run(tmp_path / "stale")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "andino-train",
            "--config",
            str(SAC_CONFIG),
            "--set",
            f"log_dir={tmp_path}",
            "run_name=stale",
        ],
    )
    assert train.main() == 2
    assert "--overwrite" in capsys.readouterr().err
    assert not (tmp_path / "stale" / "config.yaml").exists()


def test_curriculum_smoothness_column():
    """The smoothness column (last) is 5x the original weights; the final level uses 0.15."""
    schedule = yaml.safe_load(SAC_CONFIG.read_text())["curriculum"]["schedule"]
    previous = [0.00, 0.00, 0.00, 0.01, 0.02, 0.02, 0.03, 0.03, 0.03, 0.03]
    smoothness = [row[7] for row in schedule]
    assert smoothness == pytest.approx([5.0 * w for w in previous])
    assert schedule[-1][7] == pytest.approx(0.15)
