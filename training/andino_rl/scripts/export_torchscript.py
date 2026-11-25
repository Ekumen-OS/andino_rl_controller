# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Export a trained SB3 SAC actor to a self-contained TorchScript module.

The Nav2 controller plugin loads ``policy.pt`` with ``torch::jit::load``. The module maps a flat
``float32[B, 280]`` observation (24-D state followed by the row-major 16x16 costmap patch) to
``float32[B, 2]`` actions in ``[-1, 1]``; only the deterministic path ``tanh(mu)`` is exported.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from torch import nn

from andino_rl.envs import AndinoEnv
from andino_rl.utils.loading import load_sb3_model
from andino_rl.utils.paths import RUNS_DIR

_CHECK_BATCH = 32
_CHECK_TOL = 1e-5


class _DictDeterministicActor(nn.Module):
    """SB3 SAC actor with sampling stripped, taking a flat observation tensor."""

    def __init__(
        self,
        features_extractor: nn.Module,
        latent_pi: nn.Module,
        mu_head: nn.Module,
        state_dim: int,
        patch_size: int,
    ):
        super().__init__()
        self.features_extractor = features_extractor
        self.latent_pi = latent_pi
        self.mu = mu_head
        self.state_dim = state_dim
        self.patch_size = patch_size

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Split the flat tensor into state and costmap, return tanh(mu)."""
        state = obs[:, : self.state_dim]
        costmap = obs[:, self.state_dim :].reshape(-1, 1, self.patch_size, self.patch_size)
        features = self.features_extractor({"state": state, "costmap": costmap})
        return torch.tanh(self.mu(self.latent_pi(features)))


def _build_metadata() -> dict:
    """Snapshot the obs/action layout the env uses at training time."""
    return {
        "obs_dim": int(AndinoEnv.OBS_DIM),
        "obs_layout": {
            "order": "flat observation = state, then the costmap patch row-major "
            "(i = forward, j = left)",
            "state": {
                "size": int(AndinoEnv.STATE_DIM),
                "fields": [
                    {"name": "velocity_history", "size": int(AndinoEnv.VELOCITY_HISTORY_DIM)},
                    {"name": "waypoints", "size": 2 * len(AndinoEnv.LOOKAHEADS)},
                    {"name": "path_yaw_err", "size": 1},
                    {"name": "signed_cte", "size": 1},
                    {"name": "dist_goal", "size": 1},
                    {"name": "dist_goal_zone", "size": 1},
                    {"name": "goal_yaw_sin_cos", "size": 2},
                    {"name": "action_history", "size": int(AndinoEnv.ACTION_HISTORY_DIM)},
                ],
            },
            "costmap": {
                "shape": [1, int(AndinoEnv.PATCH_SIZE), int(AndinoEnv.PATCH_SIZE)],
            },
        },
        "velocity_history_len": int(AndinoEnv.VELOCITY_HISTORY_LEN),
        "action_history_len": int(AndinoEnv.ACTION_HISTORY_LEN),
        "costmap_patch_size": int(AndinoEnv.PATCH_SIZE),
        "costmap_patch_fov_m": float(AndinoEnv.PATCH_FOV),
        "robot_radius_m": float(AndinoEnv.ROBOT_RADIUS),
        "lookahead_distances_m": list(AndinoEnv.LOOKAHEADS),
        "waypoint_norm_m": float(AndinoEnv.WAYPOINT_NORM),
        "max_linear_vel_mps": float(AndinoEnv.MAX_LINEAR_VEL),
        "max_angular_vel_radps": float(AndinoEnv.MAX_ANGULAR_VEL),
        "action_layout": [
            {"name": "v_norm", "range": [-1.0, 1.0]},
            {"name": "w_norm", "range": [-1.0, 1.0]},
        ],
    }


def export_policy(model: SAC, out_pt: Path) -> dict:
    """Trace the deterministic actor to ``out_pt`` and return the metadata dict.

    Raises ``ValueError`` without saving if the module disagrees with ``model.predict``.
    """
    state_dim = int(AndinoEnv.STATE_DIM)
    patch_size = int(AndinoEnv.PATCH_SIZE)

    actor = model.policy.actor
    actor.eval()
    device = next(actor.parameters()).device
    wrapper = _DictDeterministicActor(
        actor.features_extractor, actor.latent_pi, actor.mu, state_dim, patch_size
    ).to(device)
    wrapper.eval()

    rng = np.random.default_rng(0)
    state = rng.uniform(-1.0, 1.0, (_CHECK_BATCH, state_dim)).astype(np.float32)
    costmap = rng.uniform(0.0, 1.0, (_CHECK_BATCH, 1, patch_size, patch_size)).astype(np.float32)
    flat = torch.from_numpy(np.concatenate([state, costmap.reshape(_CHECK_BATCH, -1)], axis=1))

    scripted = torch.jit.trace(wrapper, (flat[:1].to(device),))
    with torch.no_grad():
        got = scripted(flat.to(device)).cpu().numpy()
    want, _ = model.predict({"state": state, "costmap": costmap}, deterministic=True)

    diff = float(np.max(np.abs(got - want)))
    if diff > _CHECK_TOL:
        raise ValueError(
            f"exported module diverges from SB3 predict() by {diff:.2e}; refusing to export"
        )

    scripted.save(str(out_pt))
    metadata = _build_metadata()
    metadata["max_abs_diff_vs_sb3"] = diff
    return metadata


def main() -> int:
    """Load a checkpoint and write policy.pt plus its metadata JSON."""
    parser = argparse.ArgumentParser(description="Export an SB3 SAC actor to TorchScript.")
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-id", type=str, help="Run id under training/runs/; loads final.zip.")
    g.add_argument("--checkpoint", type=Path, help="Explicit path to an SB3 .zip checkpoint.")
    parser.add_argument(
        "--out", type=Path, default=None, help="Output .pt path (default: <ckpt dir>/policy.pt)."
    )
    parser.add_argument("--device", default="cpu", help="Torch device for loading and tracing.")
    args = parser.parse_args()

    ckpt = Path(args.checkpoint) if args.checkpoint else (RUNS_DIR / args.run_id / "final.zip")
    if not ckpt.is_file():
        raise SystemExit(f"checkpoint not found: {ckpt}")
    out_pt = args.out if args.out else (ckpt.parent / "policy.pt")
    out_meta = out_pt.with_name(out_pt.stem + "_metadata.json")
    out_pt.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading SAC checkpoint: {ckpt}")
    model = load_sb3_model(ckpt, device=args.device)
    metadata = export_policy(model, out_pt)
    print(f"Saved TorchScript module: {out_pt} ({out_pt.stat().st_size / 1024:.1f} KiB)")

    metadata["source_checkpoint"] = ckpt.name
    out_meta.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved metadata: {out_meta}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
