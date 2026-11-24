# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Interactive MuJoCo viewer for AndinoEnv (zero action or a loaded checkpoint)."""

from __future__ import annotations

import argparse
import sys
import time
from typing import cast

import mujoco
import mujoco.viewer
import numpy as np

from andino_rl.envs import AndinoEnv
from andino_rl.utils.loading import load_sb3_model


def main() -> int:
    """Launch the interactive MuJoCo viewer, optionally driving with a loaded checkpoint."""
    parser = argparse.ArgumentParser(description="Interactive MuJoCo viewer for AndinoEnv.")

    parser.add_argument("--checkpoint", type=str, default=None, help="optional SB3 checkpoint")
    parser.add_argument("--seconds", type=float, default=30.0)

    args = parser.parse_args()

    env = AndinoEnv(render_mode=None)
    env.reset(seed=0)
    raw = cast(AndinoEnv, env.unwrapped)

    model = load_sb3_model(args.checkpoint) if args.checkpoint else None

    end = time.time() + args.seconds
    with mujoco.viewer.launch_passive(raw.model, raw.data) as viewer:
        while viewer.is_running() and time.time() < end:
            if model is not None:
                obs = raw._get_obs()
                action, _ = model.predict(obs, deterministic=True)
            else:
                action = np.array([0.5, 0.0], dtype=np.float32)
            env.step(action)
            viewer.sync()

    env.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
