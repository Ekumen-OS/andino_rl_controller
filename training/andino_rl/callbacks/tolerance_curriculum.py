# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""SB3 callback: ramp task difficulty as the success rate climbs."""

from __future__ import annotations

from collections import deque

from stable_baselines3.common.callbacks import BaseCallback


class ToleranceCurriculumCallback(BaseCallback):
    """Progressively ramp task difficulty as the agent improves (curriculum learning)."""

    def __init__(
        self,
        train_env,
        schedule: list[tuple],
        success_threshold: float = 0.6,
        demote_threshold: float = 0.35,
        window: int = 100,
        min_episodes_at_level: int = 50,
        start_level: int = 0,
        verbose: int = 0,
    ):
        """Step through ``schedule`` based on the success rate over the last ``window`` episodes.

        Each schedule row is ``(pos_tol, yaw_tol, goal_yaw_range, max_path_length, spawn_yaw,
        cte_term, obstacles, smoothness)``, easiest level first.
        """
        super().__init__(verbose)
        if not schedule:
            raise ValueError("curriculum schedule must have at least one level")
        self._train_env = train_env
        self._schedule = list(schedule)
        self._threshold = float(success_threshold)
        self._demote_threshold = float(demote_threshold)
        self._window = int(window)
        self._min_eps = int(min_episodes_at_level)
        self._level = max(0, min(int(start_level), len(self._schedule) - 1))
        self._outcomes: deque[float] = deque(maxlen=self._window)
        self._eps_at_level = 0

    def _apply_level(self) -> None:
        (pos, yaw, yaw_range, max_len, spawn_yaw, cte_term, obs_lvl, smooth_w) = self._schedule[
            self._level
        ]

        env = self._train_env
        try:
            env.env_method("set_goal_tolerances", pos, yaw)
            env.env_method("set_goal_yaw_range", yaw_range)
            env.env_method("set_max_path_length", max_len)
            env.env_method("set_spawn_yaw", spawn_yaw)
            env.env_method("set_cte_terminate", cte_term)
            env.env_method("set_obstacles_level", obs_lvl)
            env.env_method("set_smoothness_weight", smooth_w)
            env.env_method("set_curriculum_level", self._level)
        except Exception as exc:  # pragma: no cover
            if self.verbose:
                print(f"[curriculum] failed to set tolerances on {env}: {exc}")

    def _on_training_start(self) -> None:
        self._apply_level()
        if self.verbose:
            print(
                f"[curriculum] start at level {self._level}/{len(self._schedule) - 1}: {self._schedule[self._level]}"
            )

    def _log(self, success_rate: float) -> None:
        (pos, yaw, yaw_range, max_len, spawn_yaw, cte_term, _obs_lvl, smooth_w) = self._schedule[
            self._level
        ]

        payload = {
            "curriculum/level": float(self._level),
            "curriculum/success_rate": float(success_rate),
            "curriculum/window": float(len(self._outcomes)),
            "curriculum/pos_tol": float(pos),
            "curriculum/yaw_tol": float(yaw),
            "curriculum/goal_yaw_range": float(yaw_range),
            "curriculum/max_path_length": float(max_len),
            "curriculum/spawn_yaw": float(spawn_yaw),
            "curriculum/cte_term": float(cte_term),
            "curriculum/smoothness_weight": float(smooth_w),
        }

        for k, v in payload.items():
            self.logger.record(k, v)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos") or []
        dones = self.locals.get("dones")

        if dones is None:
            dones = [False] * len(infos)

        changed = False
        for i, info in enumerate(infos):
            if not isinstance(info, dict) or not bool(dones[i]):
                continue
            self._outcomes.append(1.0 if info.get("reached_goal") else 0.0)
            self._eps_at_level += 1

            if len(self._outcomes) < self._window or self._eps_at_level < self._min_eps:
                continue

            success_rate = sum(self._outcomes) / len(self._outcomes)

            if self._level < len(self._schedule) - 1 and success_rate >= self._threshold:
                self._level += 1
                self._eps_at_level = 0
                self._outcomes.clear()
                self._apply_level()
                changed = True
                if self.verbose:
                    print(
                        f"[curriculum] advanced to level {self._level}/"
                        f"{len(self._schedule) - 1}: "
                        f"{self._schedule[self._level]} "
                        f"(success_rate={success_rate:.2f})"
                    )

            elif (
                self._level > 0
                and success_rate < self._demote_threshold
                and self._eps_at_level >= 2 * self._min_eps
            ):
                self._level -= 1
                self._eps_at_level = 0
                self._outcomes.clear()
                self._apply_level()
                changed = True
                if self.verbose:
                    print(
                        f"[curriculum] DEMOTED to level {self._level}/"
                        f"{len(self._schedule) - 1}: "
                        f"{self._schedule[self._level]} "
                        f"(success_rate={success_rate:.2f})"
                    )

        if changed or (len(self._outcomes) > 0 and self.n_calls % 100 == 0):
            sr = sum(self._outcomes) / len(self._outcomes) if self._outcomes else 0.0
            self._log(sr)

        return True
