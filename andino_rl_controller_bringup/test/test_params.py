# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Pin the Nav2 and ros2_control settings the trained policy depends on."""

from pathlib import Path
import xml.etree.ElementTree as ET

import pytest
import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / 'config'
DESCRIPTION_DIR = Path(__file__).resolve().parents[2] / 'andino_mujoco_description'
BT_XML_NAME = 'navigate_to_pose_rl.xml'


def _load_yaml(name):
    with open(CONFIG_DIR / name, encoding='utf-8') as f:
        return yaml.safe_load(f)


@pytest.fixture(scope='module')
def params():
    return _load_yaml('nav2_params.yaml')


@pytest.fixture(scope='module')
def diff_drive():
    return _load_yaml('diff_drive_controller.yaml')['diff_drive_controller']['ros__parameters']


@pytest.fixture(scope='module')
def bt_xml():
    return ET.parse(CONFIG_DIR / BT_XML_NAME).getroot()


@pytest.mark.parametrize('name', ['local_costmap', 'global_costmap'])
def test_costmap_contract(params, name):
    p = params[name][name]['ros__parameters']
    assert p['resolution'] == 0.05
    assert p['robot_radius'] == 0.12
    assert p['footprint_padding'] == 0.0
    assert 'footprint' not in p
    assert p['plugins'][-1] == 'inflation_layer'
    inflation = p['inflation_layer']
    assert inflation['plugin'] == 'nav2_costmap_2d::InflationLayer'
    assert inflation['inflation_radius'] == 0.5
    assert inflation['cost_scaling_factor'] == 4.0


def test_local_costmap_window(params):
    p = params['local_costmap']['local_costmap']['ros__parameters']
    assert p['rolling_window'] is True
    assert p['width'] == 4
    assert p['height'] == 4


def test_goal_checker(params):
    p = params['controller_server']['ros__parameters']
    assert p['goal_checker_plugins'] == ['general_goal_checker']
    checker = p['general_goal_checker']
    assert checker['plugin'] == 'nav2_controller::SimpleGoalChecker'
    assert checker['stateful'] is True
    assert checker['xy_goal_tolerance'] == 0.30
    assert checker['yaw_goal_tolerance'] == 0.30
    assert checker['xy_goal_tolerance_buffer'] == 0.0
    assert checker['path_length_tolerance'] >= 100.0
    assert checker['symmetric_yaw_tolerance'] is False


def test_controller(params):
    p = params['controller_server']['ros__parameters']
    assert p['controller_frequency'] == 30.0
    assert p['controller_plugins'] == ['FollowPath']
    follow = p['FollowPath']
    assert follow['plugin'] == 'andino_rl_nav2_controller::RLController'
    assert follow['model_path'] == '$(var model_path)'
    assert follow['lookahead_distances'] == [0.2, 0.4, 0.8]
    assert follow['max_linear_vel'] == 0.2
    assert follow['max_angular_vel'] == 1.0


def test_actuation(params, diff_drive):
    smoother = params['velocity_smoother']['ros__parameters']
    assert smoother['max_velocity'] == [0.2, 0.0, 1.0]
    assert smoother['min_velocity'] == [-0.2, 0.0, -1.0]
    assert smoother['max_accel'] == [2.5, 0.0, 3.2]
    assert smoother['max_decel'] == [-2.5, 0.0, -3.2]
    assert diff_drive['linear']['x']['max_acceleration'] == 2.5
    assert diff_drive['angular']['z']['max_acceleration'] == 3.2
    assert diff_drive['velocity_rolling_window_size'] == 1


def test_replanning_rate(params, bt_xml):
    rate_controllers = bt_xml.findall('.//RateController')
    assert len(rate_controllers) == 1
    assert rate_controllers[0].get('hz') == '0.5'
    assert rate_controllers[0].find('.//ComputePathToPose') is not None
    bt_path = params['bt_navigator']['ros__parameters']['default_nav_to_pose_bt_xml']
    assert bt_path.endswith(f'/config/{BT_XML_NAME}')


def test_navigators(params):
    assert params['bt_navigator']['ros__parameters']['navigators'] == ['navigate_to_pose']


def test_collision_monitor_disabled(params):
    p = params['collision_monitor']['ros__parameters']
    assert p['cmd_vel_in_topic'] == 'cmd_vel_smoothed'
    assert p['cmd_vel_out_topic'] == 'cmd_vel'
    assert p['polygons']
    for name in p['polygons']:
        assert p[name]['enabled'] is False
    assert p['observation_sources']
    for name in p['observation_sources']:
        assert p[name]['enabled'] is False


def test_wheel_command_limit_covers_trained_speeds():
    v_max, w_max = 0.2, 1.0
    dd = _load_yaml('diff_drive_controller.yaml')['diff_drive_controller']['ros__parameters']
    needed = (v_max + w_max * dd['wheel_separation'] / 2) / dd['wheel_radius']
    root = ET.parse(DESCRIPTION_DIR / 'urdf' / 'andino_mujoco.urdf.xacro').getroot()
    joints = [j for j in root.iter('joint') if j.get('name', '').endswith('_wheel_joint')]
    assert len(joints) == 2
    for joint in joints:
        params = {
            p.get('name'): float(p.text)
            for p in joint.find('command_interface').findall('param')
        }
        assert params['max'] >= needed
        assert params['min'] <= -needed
