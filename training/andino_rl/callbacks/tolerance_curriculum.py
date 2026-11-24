# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""SB3 callback: ramp task difficulty as the success rate climbs."""

from __future__ import annotations

from collections import deque
from typing import ClassVar

from stable_baselines3.common.callbacks import BaseCallback


class ToleranceCurriculumCallback(BaseCallback):
    """Progressively ramp task difficulty as the agent improves (curriculum learning)."""

    # (pos_tol, yaw_tol, dwell, goal_yaw_range, max_path_length,
    #  spawn_offset, spawn_yaw, cte_term, obstacles, smoothness)
    DEFAULT_SCHEDULE: ClassVar[list[tuple]] = [
        # 0: short drive, aligned spawn, loose tracking.
        (0.35, 0.35, 5, 0.00, 1.5, 0.0, 0.00, 1.0, 0, 0.00),
        # 1: longer path, small spawn-yaw perturbation.
        (0.35, 0.35, 5, 0.00, 2.5, 0.0, 0.785, 0.8, 0, 0.00),
        # 2: goal-heading rotation on a short aligned path.
        (0.35, 0.35, 6, 1.57, 1.5, 0.0, 0.00, 0.8, 0, 0.00),
        # 3: medium path, spawn yaw +-90 deg, tighter corridor.
        (0.35, 0.35, 6, 1.57, 3.5, 0.0, 1.57, 0.6, 0, 0.01),
        # 4: full spawn yaw, goal heading +-90 deg, near-full length.
        (0.35, 0.35, 6, 3.14, 4.5, 0.0, 3.14, 0.4, 0, 0.02),
        # 5: full goal heading, full room length, short dwell.
        (0.35, 0.35, 3, 6.28, 5.5, 0.0, 3.14, 0.30, 0, 0.02),
        # 6: tighter dock box, more smoothness.
        (0.32, 0.32, 3, 6.28, 5.5, 0.0, 3.14, 0.30, 0, 0.03),
        # 7: final dock box; loose corridor since replanning starts here (replan_from_level).
        (0.30, 0.30, 3, 6.28, 5.5, 0.0, 3.14, 0.60, 0, 0.03),
    ]

    def __init__(
        self,
        train_env,
        eval_env=None,
        success_threshold: float = 0.6,
        demote_threshold: float = 0.35,
        window: int = 100,
        min_episodes_at_level: int = 50,
        schedule: list[tuple] | None = None,
        start_level: int = 0,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self._train_env = train_env
        self._eval_env = eval_env
        self._schedule = list(schedule) if schedule is not None else list(self.DEFAULT_SCHEDULE)
        self._threshold = float(success_threshold)
        self._demote_threshold = float(demote_threshold)
        self._window = int(window)
        self._min_eps = int(min_episodes_at_level)
        self._level = max(0, min(int(start_level), len(self._schedule) - 1))
        self._outcomes: deque[float] = deque(maxlen=self._window)
        self._eps_at_level = 0

    def _apply_level(self) -> None:
        (pos, yaw, dwell, yaw_range, max_len, spawn_off, spawn_yaw, cte_term, obs_lvl, smooth_w) = (
            self._schedule[self._level]
        )

        for env in (self._train_env, self._eval_env):
            if env is None:
                continue
            try:
                env.env_method("set_goal_tolerances", pos, yaw, dwell)
                env.env_method("set_goal_yaw_range", yaw_range)
                env.env_method("set_max_path_length", max_len)
                env.env_method("set_spawn_offset", spawn_off)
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
        (
            pos,
            yaw,
            dwell,
            yaw_range,
            max_len,
            spawn_off,
            spawn_yaw,
            cte_term,
            _obs_lvl,
            smooth_w,
        ) = self._schedule[self._level]

        payload = {
            "curriculum/level": float(self._level),
            "curriculum/success_rate": float(success_rate),
            "curriculum/window": float(len(self._outcomes)),
            "curriculum/pos_tol": float(pos),
            "curriculum/yaw_tol": float(yaw),
            "curriculum/dwell_steps": float(dwell),
            "curriculum/goal_yaw_range": float(yaw_range),
            "curriculum/max_path_length": float(max_len),
            "curriculum/spawn_offset": float(spawn_off),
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
