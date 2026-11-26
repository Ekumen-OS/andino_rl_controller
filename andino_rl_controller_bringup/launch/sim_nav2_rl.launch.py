# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Andino in MuJoCo with SLAM and Nav2, driven by the RL controller plugin."""

import os

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    Shutdown,
    TimerAction,
)
from launch.conditions import UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    Command,
    FindExecutable,
    LaunchConfiguration,
    PathJoinSubstitution,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile, ParameterValue
from launch_ros.substitutions import FindPackageShare


def _check_model_path(context):
    model_path = LaunchConfiguration('model_path').perform(context)
    if not os.path.isfile(model_path):
        raise RuntimeError(
            f"RL policy not found at '{model_path}'. Export one with "
            '`uv run andino-export-torchscript` (in training/) and pass it with '
            '`model_path:=/abs/path/to/policy.pt`.'
        )
    return []


def generate_launch_description():
    bringup_share = FindPackageShare('andino_rl_controller_bringup')
    description_share = FindPackageShare('andino_mujoco_description')
    headless = LaunchConfiguration('headless')

    args = [
        DeclareLaunchArgument(
            'model_path',
            default_value=PathJoinSubstitution(
                [FindPackageShare('andino_rl_nav2_controller'), 'models', 'policy.pt']
            ),
            description='TorchScript policy loaded by the RL controller.',
        ),
        DeclareLaunchArgument(
            'headless',
            default_value='false',
            description='Run without the MuJoCo viewer and RViz.',
        ),
    ]

    robot_description = {
        'robot_description': ParameterValue(
            Command([
                FindExecutable(name='xacro'), ' ',
                PathJoinSubstitution([description_share, 'urdf', 'andino_mujoco.urdf.xacro']),
                ' mujoco_model_path:=',
                PathJoinSubstitution([description_share, 'mjcf', 'andino_scene_dev.xml']),
                ' headless:=', headless,
                ' use_real_ros_control:=false',
            ]),
            value_type=str,
        )
    }

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[robot_description, {'use_sim_time': True}],
    )

    controllers_yaml = PathJoinSubstitution(
        [bringup_share, 'config', 'diff_drive_controller.yaml'])
    mujoco = Node(
        package='mujoco_ros2_control',
        executable='ros2_control_node',
        emulate_tty=True,
        output='screen',
        parameters=[
            robot_description,
            {'use_sim_time': True},
            ParameterFile(controllers_yaml),
        ],
        on_exit=Shutdown(),
    )

    def spawner(controller, ros_args=()):
        spawner_args = [controller, '--controller-manager', '/controller_manager',
                        '--param-file', controllers_yaml]
        for arg in ros_args:
            spawner_args += ['--controller-ros-args', arg]
        return Node(
            package='controller_manager',
            executable='spawner',
            arguments=spawner_args,
            output='screen',
        )

    joint_state_broadcaster = spawner('joint_state_broadcaster')
    diff_drive_after_jsb = RegisterEventHandler(
        OnProcessExit(
            target_action=joint_state_broadcaster,
            on_exit=[spawner('diff_drive_controller', ros_args=[
                '-r /diff_drive_controller/cmd_vel:=/cmd_vel',
                '-r /diff_drive_controller/odom:=/odom',
            ])],
        )
    )

    # Synchronous SLAM: the async variant's delayed map->odom made the scan visibly
    # rotate with the robot during in-place turns.
    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare('slam_toolbox'), 'launch', 'online_sync_launch.py'])
        ),
        launch_arguments={
            'use_sim_time': 'true',
            'slam_params_file': PathJoinSubstitution(
                [FindPackageShare('andino_slam'), 'config', 'slam_toolbox_online_async.yaml']),
        }.items(),
    )

    nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare('andino_navigation'), 'launch', 'include',
                 'navigation_launch.py'])
        ),
        launch_arguments={
            'use_sim_time': 'true',
            'params_file': PathJoinSubstitution([bringup_share, 'config', 'nav2_params.yaml']),
            'use_composition': 'False',
            'autostart': 'true',
        }.items(),
    )

    rviz = Node(
        condition=UnlessCondition(headless),
        package='rviz2',
        executable='rviz2',
        arguments=['-d', PathJoinSubstitution([bringup_share, 'rviz', 'nav2.rviz'])],
        parameters=[{'use_sim_time': True}],
        output='screen',
    )

    return LaunchDescription([
        *args,
        OpaqueFunction(function=_check_model_path),
        robot_state_publisher,
        mujoco,
        joint_state_broadcaster,
        diff_drive_after_jsb,
        TimerAction(period=8.0, actions=[slam, nav2, rviz]),
    ])
