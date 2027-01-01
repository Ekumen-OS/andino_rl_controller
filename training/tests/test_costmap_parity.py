# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""The training costmap matches the Nav2 costmap the policy reads at deployment."""

import mujoco
import numpy as np
import pytest

from andino_rl.envs import AndinoEnv
from andino_rl.envs.costmap import INSCRIBED, LETHAL, nav2_inflation_cost
from andino_rl.envs.grid_planner import GridPlanner
from andino_rl.utils.paths import andino_mujoco_dir


def test_nav2_inflation_values():
    """Distances map to Nav2 InflationLayer costs."""
    d = np.array([0.0, 0.05, 0.12, 0.2, 0.5, 0.55])
    assert nav2_inflation_cost(d).tolist() == [
        254,
        253,
        253,
        int(252 * np.exp(-4 * 0.08)),
        int(252 * np.exp(-4 * 0.38)),
        0,
    ]


def test_small_obstacle_rasterized_true_size():
    """A 6 cm obstacle covers about its true area, not a 0.3 m cross."""
    g = GridPlanner()
    g.add_obstacle(0.0, 0.0, radius=0.06)
    assert int((g.grid >= 1.0).sum()) <= 9
    assert (g.grid >= 1.0).sum() * g.resolution**2 <= (2 * 0.06) ** 2


def test_box_bounds_symmetric():
    """A centered 0.3 m box covers 6 cells on each axis, with no +x/+y growth."""
    g = GridPlanner()
    g.add_box_obstacle(0.0, 0.0, 0.15, 0.15)
    occ = np.argwhere(g.grid >= 1.0)
    assert occ[:, 0].max() - occ[:, 0].min() == occ[:, 1].max() - occ[:, 1].min() == 5


def test_grid_to_world_returns_cell_centers():
    """grid_to_world returns the center of the cell world_to_grid picked."""
    g = GridPlanner()
    gx, gy = g.world_to_grid(0.01, -0.01)
    assert g.grid_to_world(gx, gy) == pytest.approx((0.025, -0.025))


def test_inflate_writes_normalized_nav2_cost():
    """inflate() writes nav2_cost / 254 by cell-center distance."""
    g = GridPlanner()
    g.add_obstacle(0.025, 0.025, radius=0.01)
    assert int((g.grid >= 1.0).sum()) == 1
    g.inflate()
    gx, gy = g.world_to_grid(0.025, 0.025)
    assert g.grid[gy, gx] == 1.0
    assert g.grid[gy, gx + 2] == pytest.approx(INSCRIBED / LETHAL)
    assert g.grid[gy, gx + 4] == pytest.approx(nav2_inflation_cost(np.array([0.2]))[0] / LETHAL)
    assert g.grid[gy, gx + 11] == 0.0


def test_is_collision_at_inscribed_cost(env):
    """Collision means the chassis-center cell is within the inscribed radius."""
    env.reset(seed=0)
    px, py = env.chassis_pos
    gp = env._grid_planner
    cx, cy = gp.world_to_grid(float(px), float(py))
    gp.reset_grid()
    assert not env._is_collision()
    gp.grid[cy, cx + 2] = 1.0
    gp.inflate()
    assert env._is_collision()
    gp.reset_grid()
    gp.grid[cy, cx + 3] = 1.0
    gp.inflate()
    assert not env._is_collision()


def test_patch_out_of_grid_reads_one(env):
    """Patch samples outside the grid read 1.0 and nothing exceeds 1.0."""
    env.reset(seed=0)
    env.data.qpos[0] = 4.5
    env.data.qpos[1] = 4.5
    mujoco.mj_forward(env.model, env.data)  # type: ignore # pylint: disable=no-member
    gp = env._grid_planner
    patch = env._local_costmap_patch()

    yaw = env.chassis_yaw
    px, py = env.chassis_pos
    wx = px + np.cos(yaw) * env._patch_bx - np.sin(yaw) * env._patch_by
    wy = py + np.sin(yaw) * env._patch_bx + np.cos(yaw) * env._patch_by
    oob = (np.abs(wx) >= gp.width / 2.0) | (np.abs(wy) >= gp.height / 2.0)
    assert oob.any() and not oob.all()
    assert np.all(patch[oob] == 1.0)
    assert patch.max() <= 1.0


def test_only_obstacles_crossing_lidar_plane_are_mapped(env):
    """A static obstacle is mapped exactly when its z-extent crosses the LiDAR plane."""
    lidar_z = env._lidar_height
    assert lidar_z > 0.0
    kept = set(env._static_obstacle_names)
    assert kept
    for i in range(env.model.ngeom):
        name = env.model.geom(i).name
        if not name.startswith(("wall_", "box_")):
            continue
        z, hz = env.model.geom_pos[i][2], env.model.geom_size[i][2]
        crosses = z - hz <= lidar_z <= z + hz
        assert (name in kept) == crosses


def test_lidar_height_matches_resting_robot(env):
    """The LiDAR plane used to filter obstacles is the one of the robot resting after a reset."""
    env.reset(seed=0)
    for _ in range(30):
        env.step(np.zeros(2, dtype=np.float32))
    assert env.data.site("lidar-001").xpos[2] == pytest.approx(env._lidar_height, abs=0.005)


def _scene_with(tmp_path, geoms: str):
    """Write a scene with the Andino robot and the given world geoms; return its path."""
    root = andino_mujoco_dir().resolve()
    xml = tmp_path / "scene.xml"
    xml.write_text(
        f"""<mujoco>
  <include file="{root / "mjcf" / "andino.xml"}"/>
  <compiler meshdir="{root / "meshes"}"/>
  <worldbody>
    <geom name="ground_plane" type="plane" size="5 5 0.1"/>
    {geoms}
  </worldbody>
</mujoco>"""
    )
    return str(xml)


def test_disabled_sensors_leave_rollout_unchanged(env):
    """The env skips MuJoCo sensors; observations (costmap included) and rewards do not change."""
    sensor_flag = int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
    assert env.model.opt.disableflags & sensor_flag

    with_sensors = AndinoEnv()
    try:
        with_sensors.model.opt.disableflags &= ~sensor_flag
        for e in (env, with_sensors):
            e.set_obstacles_level(2)
        obs, ref_obs = env.reset(seed=3)[0], with_sensors.reset(seed=3)[0]
        rng = np.random.default_rng(0)
        for _ in range(100):
            np.testing.assert_array_equal(obs["state"], ref_obs["state"])
            np.testing.assert_array_equal(obs["costmap"], ref_obs["costmap"])
            action = np.array([0.6, rng.uniform(-0.5, 0.5)], dtype=np.float32)
            obs, reward, terminated, truncated, _ = env.step(action)
            ref_obs, ref_reward, ref_terminated, ref_truncated, _ = with_sensors.step(action)
            assert (reward, terminated, truncated) == (ref_reward, ref_terminated, ref_truncated)
            if terminated or truncated:
                break
        assert np.any(with_sensors.data.sensordata)
        assert not np.any(env.data.sensordata)
    finally:
        with_sensors.close()


def test_obstacle_below_lidar_plane_is_dropped(tmp_path):
    """A box entirely below the LiDAR plane stays out of the grid."""
    env = AndinoEnv(
        xml_file=_scene_with(
            tmp_path,
            '<geom name="box_low" type="box" pos="1 0 0.02" size="0.1 0.1 0.02"/>'
            '<geom name="wall_tall" type="box" pos="0 2 0.25" size="2 0.05 0.25"/>',
        )
    )
    assert env._static_obstacle_names == ["wall_tall"]
    env.close()


def test_no_lidar_visible_obstacles_raises(tmp_path):
    """A scene with no LiDAR-visible static obstacle is rejected at init."""
    with pytest.raises(ValueError, match="LiDAR"):
        AndinoEnv(
            xml_file=_scene_with(
                tmp_path, '<geom name="box_low" type="box" pos="1 0 0.02" size="0.1 0.1 0.02"/>'
            )
        )
