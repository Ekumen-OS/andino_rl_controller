# andino_rl_controller

A Nav2 local controller plugin for the Andino differential-drive robot that drives with a
reinforcement-learning policy. The policy is a small CNN that consumes a local costmap patch
together with path-following state. It is trained with SAC in MuJoCo, exported to TorchScript and
run on the CPU inside the Nav2 controller server.

The repository contains these parts:

| Directory | Contents |
| --- | --- |
| `andino_rl_nav2_controller/` | C++ Nav2 controller plugin (`andino_rl_nav2_controller::RLController`) |
| `andino_rl_controller_bringup/` | Launch files and Nav2 configuration for a MuJoCo + Nav2 demo |
| `andino_mujoco_description/` | MuJoCo model, `ros2_control` description and controller configuration of Andino, vendored from `Ekumen-OS/andino_mujoco` |
| `mujoco_vendor/` | MuJoCo 4.0.1 vendor package, vendored from `pal-robotics/mujoco_vendor` (the released Lyrical one ships MuJoCo 3.12) |
| `training/` | Python training pipeline: MuJoCo environment, CNN policy, TorchScript export |

## How it works

Every controller tick the plugin builds a 280-D observation (a 24-D state vector followed by a
16x16 patch of the local costmap), runs the policy and scales its `[v, w]` output by the velocity
bounds. The state combines the last measured velocities and actions, waypoints 0.2, 0.4 and
0.8 m ahead on the plan, heading and cross-track error, and distance and heading to the goal. The
training environment and the plugin implement the same observation, costmap and path processing;
C++ tests check the plugin against fixtures generated from the training code. The observation
layout and parameters are documented in the
[plugin README](andino_rl_nav2_controller/README.md).

## Quickstart

The ROS tooling runs in a Docker image (ROS Lyrical on Ubuntu 26.04, rosdep dependencies and a CPU-only libtorch).
The image imports the robot dependencies listed in `andino_rl_controller.repos` itself, so the
demo only needs a clone of this repository:

```bash
mkdir -p ws/src && cd ws
git clone https://github.com/Ekumen-OS/andino_rl_controller.git src/andino_rl_controller
xhost +local:  # lets the container open the MuJoCo viewer and RViz on your X11 display
docker compose -f src/andino_rl_controller/docker/compose.yaml run --rm dev
```

The first build downloads the MuJoCo 4.0.1 release from GitHub and builds `mujoco_ros2_control`
from source, so it needs network access and takes longer.

The container runs as uid 1000; export `DOCKER_USER="$(id -u):$(id -g)"` first if your user has a
different uid. The container uses the host network, so its ROS nodes see every ROS 2 session on
the host or LAN with the same domain: export a distinct `ROS_DOMAIN_ID` before `docker compose
run` for each concurrent session (for example two demos on one machine). The compose file mounts
the repository at `/ws/src/andino_rl_controller` and keeps `/ws/build` and `/ws/install` in named
volumes, so builds persist across container runs (`docker compose -f
src/andino_rl_controller/docker/compose.yaml down -v` resets them). Inside the container:

```bash
cd /ws && colcon build
source install/setup.bash
```

### Policy

A trained policy ships in `andino_rl_nav2_controller/models/policy.pt`, with its training
metadata in `policy_metadata.json` next to it. The launch file loads it by default. It is the
11.2M-step checkpoint of the default run: later checkpoints turn faster at goal acceptance
without reaching goals more often.

To use your own, train and export it as described in [training/README.md](training/README.md)
then either:

- copy `policy.pt` to `andino_rl_nav2_controller/models/policy.pt` and rebuild; or
- pass its path to the launch file. Paths are inside the container, for example
  `model_path:=/ws/src/andino_rl_controller/training/runs/andino_sac/policy.pt`.

### Demo

Start the demo (it needs a display for the MuJoCo viewer and RViz; add `headless:=true` to run
without):

```bash
ros2 launch andino_rl_controller_bringup sim_nav2_rl.launch.py
```

Send a goal with RViz's "2D Goal Pose" tool or the `navigate_to_pose` action.

## Training

Training runs on the host, not in the Docker image. As configured, `uv sync` installs CUDA 12.8
PyTorch wheels and therefore works on Linux only; training falls back to the CPU when no GPU is
present. See [training/README.md](training/README.md) for setup, training, evaluation and the
TorchScript export. Python tests run with `uv run pytest` in `training/`.

## Limitations

- The policy is tuned in simulation only. It has not been validated on a real robot.
- The observation uses only the local costmap. The demo costmaps are fed by LiDAR alone.
- The Nav2 collision monitor is disabled in the demo.
- The demo supports `NavigateToPose` only; the replanning rate in its behavior tree (0.5 Hz)
  matches the training environment.
- The costmap resolution, robot radius, inflation parameters, goal tolerances and velocity limits
  are part of the policy's contract; change them together with retraining
  (`andino_rl_controller_bringup/test/test_params.py` pins the demo values).

## Third-party files

Three files in `andino_rl_controller_bringup/` are adapted from [Nav2](https://github.com/ros-navigation/navigation2)
files (directly or through `andino_navigation`) and are licensed under Apache-2.0, with
modifications by Ekumen Inc. Their headers carry the attribution; the license text is in
[LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).

- `config/nav2_params.yaml`
- `config/navigate_to_pose_rl.xml`
- `rviz/nav2.rviz`

Two vendored packages keep their upstream Apache-2.0 license and notices. Each lists its
modifications under "Changes from upstream" in its own README:

- `andino_mujoco_description/`, from
  [Ekumen-OS/andino_mujoco](https://github.com/Ekumen-OS/andino_mujoco) at commit `fee4d54`
- `mujoco_vendor/`, from [pal-robotics/mujoco_vendor](https://github.com/pal-robotics/mujoco_vendor)
  at commit `1c46fbb`

## Maintainers

- Francisco Vazquez <francisco.vazquez@ekumenlabs.com>
- Lucas Chiesa <lucas@ekumenlabs.com>

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to contribute.

## Credits

Tomas Lorente, Francisco Vazquez, Lucas Chiesa, Javier Balloffet.

## License

BSD-3-Clause. See [LICENSE](LICENSE). The files and the `andino_mujoco_description/` and `mujoco_vendor/` packages listed under
"Third-party files" are Apache-2.0 (see [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)).
