# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""The eval callback's background process."""

import pytest
from stable_baselines3 import SAC
from stable_baselines3.common.logger import Logger
from stable_baselines3.common.vec_env import DummyVecEnv

from andino_rl.callbacks import BackgroundEvalCallback
from andino_rl.envs import AndinoEnv
from andino_rl.models import CostmapCNN


@pytest.fixture(name="callback")
def _callback(tmp_path):
    """A callback attached to an untrained SAC model, with one episode per eval."""
    env = DummyVecEnv([AndinoEnv])
    env.env_method("set_max_path_length", 1.5)
    model = SAC(
        "MultiInputPolicy",
        env,
        buffer_size=10,
        device="cpu",
        seed=0,
        policy_kwargs={"features_extractor_class": CostmapCNN, "net_arch": [16]},
    )
    model.set_logger(Logger(folder=None, output_formats=[]))
    callback = BackgroundEvalCallback(env_kwargs={}, run_dir=tmp_path, n_episodes=1)
    callback.init_callback(model)
    callback.num_timesteps = 7
    yield callback
    callback._stop()
    env.close()


def test_process_matches_in_process_eval(callback, tmp_path):
    """The eval process logs what the same eval gives in this process."""
    callback._launch()
    assert callback._conn.poll(60)
    callback._drain()

    expected = callback._evaluator.evaluate(callback.model.policy, callback._read_curriculum(), 7)
    logged = callback.logger.name_to_value
    for key in ("mean_reward", "mean_progress", "timeout_rate", "mean_reward_clean"):
        assert logged[f"eval/{key}"] == pytest.approx(expected[key], rel=1e-5)
    assert (tmp_path / "eval_traj_0000000007.png").exists()
    assert not callback._busy


def test_failed_eval_is_reported_and_the_process_survives(callback, capsys):
    """An exception inside an eval is printed, and the same process serves the next one."""
    callback._evaluator.env_kwargs = {"no_such_argument": 1}
    callback._start()
    pid = callback._process.pid
    callback._launch()
    assert callback._conn.poll(60)
    callback._drain()
    assert "no_such_argument" in capsys.readouterr().out
    assert callback._process.pid == pid and callback._process.is_alive() and not callback._busy


def test_dead_process_is_replaced(callback, capsys):
    """Killing the eval process loses that eval only; the next one starts a new process."""
    callback._start()
    callback._launch()
    callback._process.kill()
    callback._process.join()
    callback._drain()
    assert "died" in capsys.readouterr().out

    callback._launch()
    assert callback._conn.poll(60)
    callback._drain()
    assert "eval/mean_reward" in callback.logger.name_to_value


def test_process_stops_with_training(callback):
    """No eval process outlives training."""
    callback._on_training_start()
    process = callback._process
    callback.on_training_end()
    assert process.exitcode is not None


def test_process_that_died_idle_is_replaced(callback):
    """An eval still runs when the eval process died since the previous one."""
    callback._start()
    callback._process.kill()
    callback._process.join()

    callback._launch()
    assert callback._busy
    assert callback._conn.poll(60)
    callback._drain()
    assert "eval/mean_reward" in callback.logger.name_to_value
