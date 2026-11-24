# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Costmap CNN feature extractor for the SB3 MultiInputPolicy."""

from __future__ import annotations

import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class CostmapCNN(BaseFeaturesExtractor):
    """Fuse a CNN embedding of the (1, 16, 16) costmap patch with an MLP embedding of the state."""

    def __init__(self, observation_space: spaces.Dict, features_dim: int = 256):
        super().__init__(observation_space, features_dim)

        # (B, 1, 16, 16) -> (B, 16, 8, 8) -> (B, 32, 4, 4) -> 512 -> 128
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(512, 128),
            nn.ReLU(),
        )

        state_dim = int(observation_space.spaces["state"].shape[0])  # type: ignore[index]
        self.state_net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
        )

        self.fusion = nn.Sequential(
            nn.Linear(128 + 64, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return the fused feature vector for a batch of Dict observations."""
        costmap_feat = self.cnn(observations["costmap"])
        state_feat = self.state_net(observations["state"])
        combined = torch.cat([costmap_feat, state_feat], dim=-1)
        return self.fusion(combined)
