# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the CostmapCNN extractor and the Dict observation pipeline."""

from __future__ import annotations

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import SAC

from andino_rl.envs.andino_nav_env import AndinoEnv
from andino_rl.models.costmap_cnn import CostmapCNN
from andino_rl.utils.symmetry import (
    SymmetricDictReplayBuffer,
    mirror_obs,
)


def test_dict_observation_space():
    """AndinoEnv produces a valid Dict observation space and finite, bounded observations."""
    env = AndinoEnv()
    assert isinstance(env.observation_space, spaces.Dict)
    assert "state" in env.observation_space.spaces
    assert "costmap" in env.observation_space.spaces
    assert env.observation_space.spaces["state"].shape == (AndinoEnv.STATE_DIM,)
    assert env.observation_space.spaces["costmap"].shape == (
        1,
        AndinoEnv.PATCH_SIZE,
        AndinoEnv.PATCH_SIZE,
    )

    obs, _ = env.reset(seed=0)
    assert isinstance(obs, dict)
    assert obs["state"].shape == (AndinoEnv.STATE_DIM,)
    assert obs["costmap"].shape == (1, AndinoEnv.PATCH_SIZE, AndinoEnv.PATCH_SIZE)
    assert np.all(np.isfinite(obs["state"]))
    assert np.all(np.isfinite(obs["costmap"]))
    assert np.all(obs["costmap"] >= 0.0) and np.all(obs["costmap"] <= 1.0)
    env.close()


def test_costmap_cnn_forward():
    """Verify that CostmapCNN extracts and fuses spatial and kinematic features."""
    env = AndinoEnv()
    extractor = CostmapCNN(env.observation_space, features_dim=256)

    obs, _ = env.reset(seed=42)
    torch_obs = {
        "state": torch.from_numpy(obs["state"]).unsqueeze(0),
        "costmap": torch.from_numpy(obs["costmap"]).unsqueeze(0),
    }

    features = extractor(torch_obs)
    assert features.shape == (1, 256)
    assert torch.all(torch.isfinite(features))
    env.close()


def test_mirror_dict_obs():
    """Verify that mirror_obs accurately reflects both state vector and 2D costmap image."""
    state = np.zeros(24, dtype=np.float32)
    state[1] = 0.5  # w_t
    state[7] = 0.3  # wp_y
    state[12] = 0.2  # rel_path_yaw
    state[13] = 0.4  # signed_cte

    costmap = np.zeros((1, 16, 16), dtype=np.float32)
    costmap[0, 0, 0] = 1.0  # left corner

    obs_dict = {"state": state, "costmap": costmap}
    m_dict = mirror_obs(obs_dict)

    assert m_dict["state"][1] == -0.5
    assert m_dict["state"][7] == -0.3
    assert m_dict["state"][12] == -0.2
    assert m_dict["state"][13] == -0.4
    # Horizontal flip along last axis (16)
    assert m_dict["costmap"][0, 0, 15] == 1.0
    assert m_dict["costmap"][0, 0, 0] == 0.0


def test_multiinput_policy_learn_step():
    """Verify that SAC MultiInputPolicy trains with CostmapCNN and SymmetricDictReplayBuffer."""
    env = AndinoEnv()
    policy_kwargs = {
        "features_extractor_class": CostmapCNN,
        "features_extractor_kwargs": {"features_dim": 256},
        "net_arch": [256, 256],
    }
    model = SAC(
        "MultiInputPolicy",
        env,
        policy_kwargs=policy_kwargs,
        replay_buffer_class=SymmetricDictReplayBuffer,
        learning_starts=5,
        buffer_size=500,
        verbose=0,
    )

    model.learn(total_timesteps=20)
    assert model.replay_buffer.size() > 0
    env.close()
