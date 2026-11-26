# andino_mujoco_description

MuJoCo model of the Andino robot (MJCF scenes, meshes), its `ros2_control` xacro description and
the diff-drive controller configuration.

## Origin

Vendored from [Ekumen-OS/andino_mujoco](https://github.com/Ekumen-OS/andino_mujoco) at commit
`fee4d54cb0e6c62c24aac3428d075fe7d4289526`, directory `andino_mujoco/andino_mujoco_description/`.
The upstream repository is not a ROS package; it is vendored here so it can be fixed in this
repository and upstreamed later.

## License

Apache-2.0, as upstream (see `LICENSES/Apache-2.0.txt` at the repository root). The upstream
files keep their license and notices.

## Changes from upstream

- Added `package.xml`, `CMakeLists.txt` and this `README.md`, which make the directory a ROS
  package that installs `config`, `meshes`, `mjcf` and `urdf`. `CMakeLists.txt` carries an SPDX
  header and requires CMake 3.10.
- Added `LICENSE`, a copy of the Apache-2.0 license text.
- `urdf/andino_mujoco.urdf.xacro`: the wheel velocity `command_interface` limits of both wheel
  joints are raised from `-5.0`/`5.0` rad/s to `-10.0`/`10.0` rad/s. The trained policy needs up to
  about 8.9 rad/s on a wheel at the maximum linear and angular velocities.
