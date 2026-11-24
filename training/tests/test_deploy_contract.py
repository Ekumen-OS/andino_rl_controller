# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""The demo's Nav2 / ros2_control settings match the constants the policy is trained with."""

import xml.etree.ElementTree as ET

import pytest
import yaml

from andino_rl.envs import AndinoEnv, costmap
from andino_rl.utils.paths import CONFIGS_DIR, REPO_ROOT

BRINGUP_CONFIG = REPO_ROOT / "andino_rl_controller_bringup" / "config"


def _yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture(name="nav2", scope="module")
def _nav2_fixture():
    """Nav2 parameters of the demo."""
    return _yaml(BRINGUP_CONFIG / "nav2_params.yaml")


@pytest.fixture(name="diff_drive", scope="module")
def _diff_drive_fixture():
    """diff_drive_controller parameters of the demo."""
    return _yaml(BRINGUP_CONFIG / "diff_drive_controller.yaml")["diff_drive_controller"][
        "ros__parameters"
    ]


@pytest.fixture(name="train_cfg", scope="module")
def _train_cfg_fixture():
    """Training configuration."""
    return _yaml(CONFIGS_DIR / "sac.yaml")


@pytest.fixture(name="control_period", scope="module")
def _control_period_fixture(train_cfg):
    """Seconds per policy step in training (frame_skip x MuJoCo timestep)."""
    e = AndinoEnv()
    period = int(train_cfg["env"]["kwargs"]["frame_skip"]) * float(e.model.opt.timestep)
    e.close()
    return period


@pytest.mark.parametrize("name", ["local_costmap", "global_costmap"])
def test_costmap(nav2, name):
    """Both demo costmaps use the training costmap parameters."""
    p = nav2[name][name]["ros__parameters"]
    assert p["resolution"] == costmap.RESOLUTION
    assert p["robot_radius"] == costmap.INSCRIBED_RADIUS == AndinoEnv.ROBOT_RADIUS
    assert p["inflation_layer"]["inflation_radius"] == costmap.INFLATION_RADIUS
    assert p["inflation_layer"]["cost_scaling_factor"] == costmap.COST_SCALING


def test_controller(nav2, control_period):
    """Plugin parameters and control rate match the training env."""
    p = nav2["controller_server"]["ros__parameters"]
    follow = p["FollowPath"]
    assert follow["max_linear_vel"] == AndinoEnv.MAX_LINEAR_VEL
    assert follow["max_angular_vel"] == AndinoEnv.MAX_ANGULAR_VEL
    assert follow["lookahead_distances"] == list(AndinoEnv.LOOKAHEADS)
    assert follow["waypoint_norm"] == AndinoEnv.WAYPOINT_NORM
    assert p["controller_frequency"] == pytest.approx(1.0 / control_period, rel=0.02)


def test_goal_tolerances_match_final_curriculum_level(nav2, train_cfg):
    """The goal checker uses the tolerances of the hardest curriculum level."""
    pos_tol, yaw_tol = train_cfg["curriculum"]["schedule"][-1][:2]
    checker = nav2["controller_server"]["ros__parameters"]["general_goal_checker"]
    assert checker["stateful"] is True
    assert checker["xy_goal_tolerance"] == pos_tol
    assert checker["yaw_goal_tolerance"] == yaw_tol


def test_velocity_limits(nav2):
    """The velocity smoother clamps to the policy's velocity bounds."""
    smoother = nav2["velocity_smoother"]["ros__parameters"]
    assert smoother["max_velocity"] == [AndinoEnv.MAX_LINEAR_VEL, 0.0, AndinoEnv.MAX_ANGULAR_VEL]


def test_robot_geometry(diff_drive):
    """The demo's wheel geometry is the one simulated in training."""
    assert diff_drive["wheel_separation"] == AndinoEnv.BASELINE
    assert diff_drive["wheel_radius"] == AndinoEnv.WHEEL_RADIUS


def test_demo_acceleration_limits_within_actuation_dr(nav2, diff_drive, control_period):
    """The demo's per-step velocity change limit lies inside the range randomized in training."""
    smoother = nav2["velocity_smoother"]["ros__parameters"]
    lin = diff_drive["linear"]["x"]["max_acceleration"]
    ang = diff_drive["angular"]["z"]["max_acceleration"]
    assert smoother["max_accel"] == [lin, 0.0, ang]
    lo, hi = AndinoEnv.ACT_DV_MAX_RANGE
    assert lo <= lin * control_period <= hi
    lo, hi = AndinoEnv.ACT_DW_MAX_RANGE
    assert lo <= ang * control_period <= hi


def test_replanning_period_within_training_range(nav2):
    """The behavior tree's replanning period lies inside the range used in training."""
    bt_file = nav2["bt_navigator"]["ros__parameters"]["default_nav_to_pose_bt_xml"]
    bt = ET.parse(BRINGUP_CONFIG / bt_file.rsplit("/", 1)[-1]).getroot()
    (rate,) = bt.findall(".//RateController")
    period_steps = nav2["controller_server"]["ros__parameters"]["controller_frequency"] / float(
        rate.get("hz")
    )
    lo, hi = AndinoEnv.REPLAN_PERIOD_RANGE
    assert lo <= period_steps <= hi
