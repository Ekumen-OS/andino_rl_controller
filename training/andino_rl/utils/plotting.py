# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Trajectory plots for evaluation rollouts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle


def plot_trajectory(
    path: np.ndarray,
    traj: np.ndarray,
    out_path: str | Path,
    title: str,
    obs_positions: list[tuple[float, float]] | None = None,
    static_obstacles: list[tuple[float, float, float, float]] | None = None,
    speeds: np.ndarray | None = None,
    omegas: np.ndarray | None = None,
    max_linear_vel: float = 0.5,
) -> Path:
    """Render the sampled path, executed rollout, and obstacles to a PNG."""
    out_path = Path(out_path)

    if speeds is not None and len(speeds) > 0:
        fig, (ax, ax_speed) = plt.subplots(1, 2, figsize=(15, 5))
    else:
        fig, ax = plt.subplots(figsize=(8, 5))

    if obs_positions and len(obs_positions) > 0:
        obs_arr = np.array(obs_positions)
        ax.scatter(obs_arr[:, 0], obs_arr[:, 1], alpha=0.0)
        # Injected obstacle (AndinoEnv.OBSTACLE_RADIUS) plus its 0.5 m inflation halo.
        for ox, oy in obs_positions:
            ax.add_patch(Circle((ox, oy), 0.06 + 0.5, color="red", alpha=0.12))
            ax.add_patch(Circle((ox, oy), 0.06, color="red", alpha=0.7))

    if static_obstacles and len(static_obstacles) > 0:
        for ox, oy, sx, sy in static_obstacles:
            rect = Rectangle(
                (ox - sx, oy - sy), 2.0 * sx, 2.0 * sy, color="gray", alpha=0.4, label="obstacle"
            )
            ax.add_patch(rect)

    ax.plot(path[:, 0], path[:, 1], "g--", label="path")

    if len(traj) > 0:
        ax.plot(traj[:, 0], traj[:, 1], "b-", label="rollout")

    ax.scatter([path[0, 0]], [path[0, 1]], c="green", marker="o")
    ax.scatter([path[-1, 0]], [path[-1, 1]], c="red", marker="x")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True)

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles, strict=False))
    ax.legend(by_label.values(), by_label.keys())

    ax.set_title(title)

    if speeds is not None and len(speeds) > 0:
        steps = np.arange(len(speeds))
        line1 = ax_speed.plot(steps, speeds, "r-", label="forward speed")
        ax_speed.axhline(
            max_linear_vel, color="red", alpha=0.2, linestyle="--", label="max speed limit"
        )
        ax_speed.axhline(
            0.8 * max_linear_vel,
            color="orange",
            alpha=0.3,
            linestyle=":",
            label="success speed threshold",
        )
        ax_speed.set_xlabel("control step")
        ax_speed.set_ylabel("speed (m/s)", color="red")
        ax_speed.tick_params(axis="y", labelcolor="red")
        ax_speed.set_ylim(-0.2 * max_linear_vel, 1.2 * max_linear_vel)

        lines = line1

        if omegas is not None and len(omegas) > 0:
            ax_omega = ax_speed.twinx()
            line2 = ax_omega.plot(steps, omegas, "b-", label="angular velocity")
            ax_omega.axhline(
                3.0, color="blue", alpha=0.2, linestyle="--", label="max angular limit"
            )
            ax_omega.axhline(-3.0, color="blue", alpha=0.2, linestyle="--")
            ax_omega.set_ylabel("angular velocity (rad/s)", color="blue")
            ax_omega.tick_params(axis="y", labelcolor="blue")
            ax_omega.set_ylim(-3.5, 3.5)
            lines = line1 + line2

        labels = [line.get_label() for line in lines]
        ax_speed.legend(lines, labels, loc="upper right")
        ax_speed.set_title("Robot Velocity Profile")
        ax_speed.grid(True)

    fig.savefig(out_path)

    plt.close(fig)

    return out_path
