# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause

from glob import glob
import os

from setuptools import setup

PACKAGE_NAME = 'andino_rl_controller_bringup'

# The andino_mujoco model is not a ROS package: install its MJCF, meshes and URDF from the
# vcs-imported sibling checkout. colcon requires data_files sources relative to this directory.
ANDINO_MUJOCO_DIR = '../../andino_mujoco/andino_mujoco/andino_mujoco_description'
if not os.path.isdir(ANDINO_MUJOCO_DIR):
    raise RuntimeError(
        f"andino_mujoco not found at '{os.path.abspath(ANDINO_MUJOCO_DIR)}'. Import it next to "
        'this repository first: `vcs import <workspace>/src < andino_rl_controller.repos`.'
    )


def _mujoco(*patterns):
    return [f for p in patterns for f in sorted(glob(os.path.join(ANDINO_MUJOCO_DIR, p)))]


setup(
    name=PACKAGE_NAME,
    version='0.1.0',
    packages=[],
    data_files=[
        ('share/ament_index/resource_index/packages', [f'resource/{PACKAGE_NAME}']),
        (f'share/{PACKAGE_NAME}', ['package.xml']),
        (f'share/{PACKAGE_NAME}/launch', glob('launch/*.launch.py')),
        (f'share/{PACKAGE_NAME}/config', glob('config/*')),
        (f'share/{PACKAGE_NAME}/rviz', glob('rviz/*.rviz')),
        (f'share/{PACKAGE_NAME}/mjcf', _mujoco('mjcf/andino.xml', 'mjcf/andino_scene_dev.xml')),
        (f'share/{PACKAGE_NAME}/mjcf/include', _mujoco('mjcf/include/dev_world.xml')),
        (f'share/{PACKAGE_NAME}/meshes/andino', _mujoco('meshes/andino/*.stl')),
        (f'share/{PACKAGE_NAME}/meshes/components', _mujoco('meshes/components/*.stl')),
        (f'share/{PACKAGE_NAME}/meshes/sensors', _mujoco('meshes/sensors/*.stl')),
        (f'share/{PACKAGE_NAME}/urdf', _mujoco('urdf/*.xacro')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Francisco Vazquez, Lucas Chiesa',
    maintainer_email='francisco.vazquez@ekumenlabs.com, lucas@ekumenlabs.com',
    description='MuJoCo + Nav2 bringup for the Andino RL controller.',
    license='BSD-3-Clause AND Apache-2.0',
    extras_require={'test': ['pytest']},
)
