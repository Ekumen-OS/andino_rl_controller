#!/usr/bin/env bash
# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause

# Fails unless the simulation links MuJoCo 4.0.1 and no apt MuJoCo packages are installed.
set -euo pipefail

lib=/ws/install/mujoco_ros2_control/lib/libmujoco_ros2_control.so

ldd "${lib}" | grep -q 'libmujoco\.so\.4\.0\.1' \
    || { echo "FAIL: ${lib} does not link libmujoco.so.4.0.1" >&2; exit 1; }

apt_count=$(dpkg -l | grep -c 'ros-lyrical-mujoco' || true)
[ "${apt_count}" -eq 0 ] \
    || { echo "FAIL: ${apt_count} ros-lyrical-mujoco* apt packages installed" >&2; exit 1; }

echo "OK: libmujoco.so.4.0.1 linked, no apt MuJoCo packages"
