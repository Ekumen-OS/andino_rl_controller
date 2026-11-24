# andino_rl training

SAC training pipeline for the Andino RL Nav2 controller: a MuJoCo navigation environment, a
costmap-CNN policy, and a TorchScript export consumed by `andino_rl_nav2_controller`.

## Setup

The environment needs the `andino_mujoco` robot description. With the repository cloned to
`<ws>/src/andino_rl_controller`, fetch it from the workspace root:

```bash
vcs import src < src/andino_rl_controller/andino_rl_controller.repos
```

Alternatively point `ANDINO_MUJOCO_DIR` at an existing `andino_mujoco_description` directory.
Then install the Python dependencies:

```bash
cd src/andino_rl_controller/training
uv sync
```

As configured in `pyproject.toml`, PyTorch comes from the CUDA 12.8 wheel index, so `uv sync`
works on Linux only. Training uses the GPU when one is available and the CPU otherwise.

## Train

```bash
uv run andino-train --config configs/sac.yaml
```

Override any config value with `--set`, for example a short smoke run:

```bash
uv run andino-train --config configs/sac.yaml --set total_timesteps=2000 env.n_envs=2 \
  sac.learning_starts=500 eval.freq=1000 eval.n_episodes=1
```

Artifacts are written to `runs/<run_name>/` (`final.zip`, `best/`, `ckpt/`, `tb/`,
`config.yaml`). Each `run_name` is a fresh run: `andino-train` refuses to start if
`runs/<run_name>/` already holds a model or checkpoint. Set a new `run_name` (for example
`--set run_name=andino_sac_2`) or pass `--overwrite` to delete the old run's contents first.
Evaluate or watch a run with `andino-eval --run-dir runs/andino_sac` and
`andino-play --checkpoint runs/andino_sac/final.zip`.

`final.zip` is the model to deploy. `best/best_model.zip` is the checkpoint with the highest
eval reward, but that reward is measured at whatever curriculum level was active at the time, so
it usually comes from an easy early level and is not a reliable pick.

## Monitor

```bash
uv run tensorboard --logdir runs
```

## Export

```bash
uv run andino-export-torchscript --run-id andino_sac
```

This writes `runs/andino_sac/policy.pt` and `policy_metadata.json`. The module maps a
`float32[B, 280]` observation (24-D state, then the 16x16 costmap patch, row-major) to
`float32[B, 2]` actions in `[-1, 1]`. Export fails if the module disagrees with the SB3 policy.

## Deploy

Deploy the export of `final.zip` (what `--run-id` exports). Copy `policy.pt` and
`policy_metadata.json` into `andino_rl_nav2_controller/models/` and rebuild the workspace, or
export there directly with `--out ../andino_rl_nav2_controller/models/policy.pt`.

## Test

```bash
uv run pytest tests -q
```

The C++ plugin tests read fixtures generated from this package. After changing the observation,
costmap or path processing, regenerate them and commit the result:

```bash
uv run python tools/make_parity_fixtures.py
```
