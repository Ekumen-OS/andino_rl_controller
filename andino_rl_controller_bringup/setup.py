# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause

from glob import glob

from setuptools import setup

PACKAGE_NAME = 'andino_rl_controller_bringup'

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
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Francisco Vazquez, Lucas Chiesa',
    maintainer_email='francisco.vazquez@ekumenlabs.com, lucas@ekumenlabs.com',
    description='MuJoCo + Nav2 bringup for the Andino RL controller.',
    license='BSD-3-Clause AND Apache-2.0',
    extras_require={'test': ['pytest']},
)
