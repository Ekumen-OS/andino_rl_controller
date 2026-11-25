# andino_rl_nav2_controller

Nav2 controller plugin (`andino_rl_nav2_controller::RLController`, base class
`nav2_core::Controller`) that drives Andino with a TorchScript SAC policy trained in
`training/`. Every controller tick it builds the same 280-D observation as the training
environment, runs the policy on the CPU and scales its `[v, w]` action in `[-1, 1]` by the
velocity bounds.

## Observation

The raw planner path from `newPathReceived()` is transformed into the costmap's global frame and
processed like the training paths: resampled every 0.025 m, then smoothed with a 9-point moving
average. The transformed and pruned plan that the controller server passes to
`computeVelocityCommands()` is ignored, because the policy was trained on the raw path processed
this way.

| Index | Feature |
| --- | --- |
| `0:6` | measured `[v, w]` normalized by the velocity bounds and clipped to `[-1, 1]`, newest first (t, t-1, t-2) |
| `6:12` | waypoints 0.2, 0.4 and 0.8 m ahead in the robot frame, `/ waypoint_norm` |
| `12` | path tangent yaw minus robot yaw, `/ pi` |
| `13` | signed cross-track error (left positive), clipped to `[-1, 1]` m |
| `14` | distance to goal `/ 5 m`, clipped to `[0, 1]` |
| `15` | distance to goal `/ 1 m`, clipped to `[0, 1]` |
| `16:18` | sin, cos of goal yaw minus robot yaw |
| `18:24` | previous actions, newest first (t-1, t-2, t-3) |
| `24:280` | 16x16 local costmap patch over 2.4 m around the robot, row-major (row = forward, column = left); cost `/ 254`, clipped to 1; outside the costmap = 1 |

The observation math lives in `src/path_processing.cpp` and `src/observation.cpp` (no ROS or
torch). The tests check it against fixtures generated from the training environment by
`training/tools/make_parity_fixtures.py`.

## Parameters

| Key | Default | Notes |
| --- | --- | --- |
| `model_path` | `<share>/andino_rl_nav2_controller/models/policy.pt` | TorchScript policy mapping `[1, 280] -> [1, 2]`; `configure()` fails on anything else, including SB3 `.zip` checkpoints |
| `lookahead_distances` | `[0.2, 0.4, 0.8]` | m; exactly 3 entries |
| `max_linear_vel` | `0.2` | m/s, > 0; scales `action[0]` and normalizes the measured speed |
| `max_angular_vel` | `1.0` | rad/s, > 0; scales `action[1]` and normalizes the measured yaw rate |
| `waypoint_norm` | `10.0` | waypoint normalization divisor |

Keep the velocity bounds and lookaheads equal to the training environment's values.

Export a policy from a training run with:

```bash
cd training
uv run andino-export-torchscript --run-id <run> --out ../andino_rl_nav2_controller/models/policy.pt
```

## Building

CMake looks for libtorch, in order, at `-DTORCH_CMAKE_PREFIX=<libtorch>/share/cmake`, at the
`TORCH_CMAKE_PREFIX` environment variable (set in the dev image), and at the PyTorch installed
for `python3`.

The training lock pins a CUDA PyTorch. Do not build against it for the robot: the plugin would
link `libtorch_cuda.so` and fail to load without the NVIDIA libraries, even though inference
runs on the CPU. Install a CPU-only PyTorch with the same version as the one that exported the
policy into a separate venv and point CMake at it:

```bash
python3 -m venv ~/torch-cpu
~/torch-cpu/bin/pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
colcon build --packages-select andino_rl_nav2_controller --cmake-args \
  -DTORCH_CMAKE_PREFIX="$(~/torch-cpu/bin/python -c 'import torch.utils; print(torch.utils.cmake_prefix_path)')" \
  -DCMAKE_BUILD_TYPE=Release
```

Check that the plugin does not depend on CUDA:

```bash
readelf -d install/andino_rl_nav2_controller/lib/libandino_rl_nav2_controller.so | grep NEEDED
# expect libtorch_cpu.so and libc10.so, no libtorch_cuda.so
```

On aarch64 (for example a Raspberry Pi 5) the CPU wheel is already NEON-optimized; build with
`-DCMAKE_BUILD_TYPE=Release` so the plugin's own code is optimized too.
