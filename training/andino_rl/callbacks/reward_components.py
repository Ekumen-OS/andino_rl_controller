# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""SB3 callback: log per-episode sums of the reward components."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from stable_baselines3.common.callbacks import BaseCallback


class RewardComponentsCallback(BaseCallback):
    """Accumulate and log per-episode reward component sums via the SB3 logger."""

    def __init__(
        self,
        keys: Iterable[str] = (
            "reward_total",
            "reward_progress",
            "reward_speed",
            "reward_cte",
            "reward_heading",
            "reward_goal_approach",
            "reward_goal_yaw",
            "reward_goal_hold",
            "reward_overspeed",
            "reward_ang_overspeed",
            "reward_clearance",
            "reward_smoothness",
            "reward_terminal_goal",
        ),
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self._keys = tuple(keys)
        self._ep_accum: dict[int, dict[str, float]] = defaultdict(
            lambda: {k: 0.0 for k in self._keys}
        )
        self._episode_count = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos") or []
        dones = self.locals.get("dones")

        if dones is None:
            dones = [False] * len(infos)

        for i, info in enumerate(infos):
            if not isinstance(info, dict):
                continue

            acc = self._ep_accum[i]
            for k in self._keys:
                if k in info:
                    acc[k] += float(info[k])

            if bool(dones[i]):
                self._episode_count += 1
                payload: dict[str, float] = {f"episode/{k}": acc[k] for k in self._keys}
                payload["episode/index"] = float(self._episode_count)
                if "path_length" in info:
                    payload["episode/path_length"] = float(info["path_length"])
                if "term_reason" in info:
                    payload["episode/reached_goal"] = float(info["term_reason"] == "goal")
                for k, v in payload.items():
                    self.logger.record(k, v)
                self._ep_accum[i] = {k: 0.0 for k in self._keys}

        return True
