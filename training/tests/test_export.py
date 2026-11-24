# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""TorchScript export parity with the SB3 policy."""

import numpy as np
import torch
from stable_baselines3 import SAC

from andino_rl.envs import AndinoEnv
from andino_rl.models import CostmapCNN
from andino_rl.scripts.export_torchscript import export_policy


def test_export_matches_sb3_on_random_obs(tmp_path):
    """The exported module reproduces the SB3 policy actions."""
    env = AndinoEnv()
    model = SAC(
        "MultiInputPolicy",
        env,
        policy_kwargs={
            "features_extractor_class": CostmapCNN,
            "features_extractor_kwargs": {"features_dim": 32},
            "net_arch": [32],
        },
        device="cpu",
    )
    out = tmp_path / "p.pt"
    meta = export_policy(model, out)
    scripted = torch.jit.load(str(out))

    rng = np.random.default_rng(0)
    state = rng.uniform(-1, 1, (32, 24)).astype(np.float32)
    costmap = rng.uniform(0, 1, (32, 1, 16, 16)).astype(np.float32)
    flat = np.concatenate([state, costmap.reshape(32, -1)], axis=1)
    with torch.no_grad():
        got = scripted(torch.from_numpy(flat)).numpy()
    want, _ = model.predict({"state": state, "costmap": costmap}, deterministic=True)

    assert got.shape == (32, 2)
    assert np.max(np.abs(got - want)) < 1e-5
    assert meta["obs_dim"] == 280
    layout = meta["obs_layout"]
    state_fields = layout["state"]["fields"]
    assert layout["state"]["size"] == 24 == sum(f["size"] for f in state_fields)
    assert "costmap_patch" not in {f["name"] for f in state_fields}
    assert layout["costmap"]["shape"] == [1, 16, 16]
    assert layout["state"]["size"] + int(np.prod(layout["costmap"]["shape"])) == meta["obs_dim"]
    env.close()
