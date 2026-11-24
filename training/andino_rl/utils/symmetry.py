# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Bilateral symmetry transforms and a mirroring replay buffer for differential-drive robots."""

from __future__ import annotations

from typing import Any

import numpy as np
from stable_baselines3.common.buffers import DictReplayBuffer


def mirror_action(action: np.ndarray) -> np.ndarray:
    """Reflect an action across the robot symmetry plane: [v, w] -> [v, -w]."""
    m = action.copy()
    m[..., 1] = -m[..., 1]
    return m


def mirror_state_vec(state: np.ndarray) -> np.ndarray:
    """Reflect the 24-D state vector across the robot symmetry plane."""
    m = state.copy()
    is_1d = m.ndim == 1
    if is_1d:
        m = m[np.newaxis, :]

    # Lateral components: angular velocity history, waypoint y, path yaw, CTE,
    # sin(goal yaw error), angular action history.
    lateral = [1, 3, 5, 7, 9, 11, 12, 13, 16, 19, 21, 23]
    m[:, lateral] = -m[:, lateral]

    return m[0] if is_1d else m


def mirror_costmap_patch(costmap: np.ndarray) -> np.ndarray:
    """Reflect the costmap patch along its lateral (left) axis."""
    return np.flip(costmap, axis=-1).copy()


def mirror_obs(obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Reflect a Dict observation across the robot symmetry plane."""
    return {
        "state": mirror_state_vec(obs["state"]),
        "costmap": mirror_costmap_patch(obs["costmap"]),
    }


class SymmetricDictReplayBuffer(DictReplayBuffer):
    """DictReplayBuffer that also stores the mirrored copy of every transition."""

    def add(  # type: ignore[override]
        self,
        obs: dict[str, np.ndarray],
        next_obs: dict[str, np.ndarray],
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        infos: list[dict[str, Any]],
    ) -> None:
        super().add(obs, next_obs, action, reward, done, infos)
        super().add(
            mirror_obs(obs), mirror_obs(next_obs), mirror_action(action), reward, done, infos
        )
