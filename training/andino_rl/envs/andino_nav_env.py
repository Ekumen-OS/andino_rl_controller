# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Path-following navigation env for the Andino robot in MuJoCo, with a local costmap patch."""

# pylint: disable=too-many-lines

from __future__ import annotations

import contextlib
import tempfile
from collections import deque
from pathlib import Path
from typing import Any, ClassVar

import mujoco
import numpy as np
from gymnasium import spaces, utils
from gymnasium.envs.mujoco.mujoco_env import MujocoEnv

from andino_rl.utils.paths import andino_mujoco_dir

from .costmap import INSCRIBED, LETHAL
from .grid_planner import GridPlanner
from .path_processing import PATH_SPACING, path_tangent_yaw, process_path

SCENE_TEMPLATE = Path(__file__).resolve().parent / "andino_scene_rl.xml"

DEFAULT_CAMERA_CONFIG = {
    "distance": 4.0,
    "azimuth": 90.0,
    "elevation": -30.0,
    "lookat": (0.0, 0.0, 0.0),
}


def render_scene_xml(out_dir: Path) -> Path:
    """Write the RL scene XML, pointing at the andino_mujoco_description assets, into ``out_dir``."""
    root = andino_mujoco_dir().resolve()
    xml = SCENE_TEMPLATE.read_text().format(
        meshdir=root / "meshes", scene=root / "mjcf" / "andino_scene_dev.xml"
    )
    path = out_dir / "andino_scene_rl.xml"
    path.write_text(xml)
    return path


class AndinoEnv(MujocoEnv, utils.EzPickle):  # pylint: disable=too-many-instance-attributes
    """Path following to a goal pose with a Dict observation: 24-D state and a 16x16 costmap patch.

    Actions are normalized ``[v, w]`` in ``[-1, 1]`` scaled by ``MAX_LINEAR_VEL`` /
    ``MAX_ANGULAR_VEL``. State layout: ``[vel_hist(6) | waypoints(6) | path_yaw/pi | cte |
    dist/5 | dist/GOAL_ZONE_RADIUS | sin, cos goal yaw err | act_hist(6)]``. The costmap patch is
    sampled row-major in the body frame (i = forward, j = left) over ``PATCH_FOV``.
    """

    metadata: ClassVar[dict] = {"render_modes": ["human", "rgb_array", "depth_array"]}

    MAX_EPISODE_STEPS = 8000

    INITIAL_PATH_LENGTH = 4.0
    MAX_PATH_LENGTH = 20.0

    WHEEL_RADIUS = 0.030
    BASELINE = 0.135
    MAX_LINEAR_VEL = 0.2
    MAX_ANGULAR_VEL = 1.0

    LOOKAHEADS = (0.2, 0.4, 0.8)
    WAYPOINT_NORM = 10.0

    CTE_NORM = 1.0
    CTE_TERMINATE = 1.0
    PROGRESS_WEIGHT = 0.6
    SPEED_WEIGHT = 0.1
    CTE_WEIGHT = 0.2
    HEADING_WEIGHT = 0.1
    HEADING_ALIGN_WEIGHT = 0.2
    BACKWARD_DRIVE_WEIGHT = 0.2
    SPIN_PENALTY_WEIGHT = 0.15
    TRANSIT_STEP_PENALTY = 0.01
    AVOID_INCENTIVE_WEIGHT = 0.05

    DEFAULT_POS_TOL = 0.25
    DEFAULT_YAW_TOL = 0.25
    GOAL_ZONE_RADIUS = 1.0
    GOAL_YAW_WEIGHT = 0.5
    GOAL_HOLD_WEIGHT = 0.5
    TERMINAL_GOAL_BONUS = 40.0
    # Fraction of the terminal bonus lost when arriving at full linear or angular speed.
    ARRIVAL_SPEED_DISCOUNT = 0.75
    GOAL_APPROACH_WEIGHT = 1.0
    DOCK_POTENTIAL_WEIGHT = 0.5
    OVERSPEED_WEIGHT = 0.3
    # Goal-zone turn-rate limit: weight, and allowed rad/s per rad of remaining yaw error.
    ANG_OVERSPEED_WEIGHT = 3.0
    YAW_SETTLE_GAIN = 1.0
    # Action-smoothness penalty multiplier inside the goal zone.
    GOAL_ZONE_SMOOTH_MULT = 10.0

    CLEARANCE_WEIGHT = 0.15
    CLEARANCE_DEADZONE = 0.5
    # Chassis-center cell at inscribed (253) or lethal (254) cost.
    COLLISION_COST = (INSCRIBED - 0.5) / LETHAL
    COLLISION_PENALTY = 10.0

    OBSTACLE_RADIUS = 0.06
    # Extra auto-budget steps per injected obstacle.
    OBSTACLE_STEP_ALLOWANCE = 200

    _FRICTION_SCALE_RANGE = (0.7, 1.3)
    _MASS_SCALE_RANGE = (0.9, 1.1)

    # Sim-to-deploy robustness ranges, sampled per episode when the matching toggle is on.
    REPLAN_PERIOD_RANGE = (30, 72)  # control steps between replans
    ACT_DV_MAX_RANGE = (0.03, 0.15)  # max |delta v| per step (m/s)
    ACT_DW_MAX_RANGE = (0.06, 0.25)  # max |delta w| per step (rad/s)
    ACT_LATENCY_MAX = 2  # control steps
    ACT_SCALE_RANGE = (0.85, 1.15)
    ACT_NOISE_STD = 0.02
    OBS_VEL_LAG_MAX = 2  # control steps
    OBS_VEL_NOISE_STD = 0.02  # normalized velocity units
    # With actuation DR on, this fraction of episodes runs unperturbed so dithering is not
    # always filtered by the randomized rate limiter.
    ACT_DR_OFF_PROB = 0.25

    VELOCITY_HISTORY_LEN = 3
    VELOCITY_HISTORY_DIM = VELOCITY_HISTORY_LEN * 2
    ACTION_HISTORY_LEN = 3
    ACTION_HISTORY_DIM = ACTION_HISTORY_LEN * 2
    STATE_DIM = 12 + VELOCITY_HISTORY_DIM + ACTION_HISTORY_DIM  # 24
    PATCH_SIZE = 16
    PATCH_FOV = 2.4  # m, egocentric window side
    PATCH_DIM = PATCH_SIZE * PATCH_SIZE
    OBS_DIM = STATE_DIM + PATCH_DIM  # 280

    ROBOT_RADIUS = 0.12
    LIDAR_SETTLE_TIME = 1.0  # s of simulated rest before reading the LiDAR height

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        xml_file: str | None = None,
        frame_skip: int = 33,
        randomize: bool = False,
        fixed_path_length: float | None = None,
        initial_path_length: float | None = None,
        max_path_length: float | None = None,
        max_episode_steps: int | None = None,
        replan: bool = False,
        replan_from_level: int = 0,
        actuation_dr: bool = False,
        actuation_dr_from_level: int = 0,
        actuation_dr_full_level: int = 0,
        live_render: bool = False,
        **kwargs,
    ):
        """Initialize the env; ``xml_file`` defaults to the andino_mujoco_description dev-world scene.

        ``max_episode_steps=None`` sizes the step limit per episode from the path length. The
        ``*_from_level`` / ``*_full_level`` arguments gate replanning and actuation DR on the
        curriculum level.
        """
        utils.EzPickle.__init__(
            self,
            xml_file,
            frame_skip,
            randomize,
            fixed_path_length,
            initial_path_length,
            max_path_length,
            max_episode_steps,
            replan,
            replan_from_level,
            actuation_dr,
            actuation_dr_from_level,
            actuation_dr_full_level,
            live_render,
            **kwargs,
        )

        self._replan_enabled = bool(replan)
        self._replan_from_level = int(replan_from_level)
        self._actuation_dr = bool(actuation_dr)
        self._actuation_dr_from_level = int(actuation_dr_from_level)
        self._actuation_dr_full_level = int(actuation_dr_full_level)
        self._curriculum_level = 10_000
        self._act_intensity = 1.0
        # Whether the current episode applies actuation DR (drawn per episode at reset).
        self._act_dr_active = False
        self._randomize = bool(randomize)
        self._fixed_path_length: float | None = (
            float(fixed_path_length) if fixed_path_length is not None else None
        )
        self._initial_path_length = float(
            initial_path_length if initial_path_length is not None else self.INITIAL_PATH_LENGTH
        )
        self._max_path_length = float(
            max_path_length if max_path_length is not None else self.MAX_PATH_LENGTH
        )
        self._auto_episode_budget = max_episode_steps is None
        self._max_episode_steps = int(
            max_episode_steps if max_episode_steps is not None else self.MAX_EPISODE_STEPS
        )

        self._pos_tol = self.DEFAULT_POS_TOL
        self._yaw_tol = self.DEFAULT_YAW_TOL
        self._goal_xy_latched = False
        self._goal_yaw_range = 0.0
        self._goal_yaw = 0.0
        self._spawn_yaw = 0.0
        self._obstacles_level = 0
        self._cte_terminate = self.CTE_TERMINATE
        self._smoothness_weight = 0.0

        observation_space = spaces.Dict(
            {
                "state": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(self.STATE_DIM,), dtype=np.float32
                ),
                "costmap": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(1, self.PATCH_SIZE, self.PATCH_SIZE),
                    dtype=np.float32,
                ),
            }
        )

        # The generated scene is only read while the model compiles.
        with tempfile.TemporaryDirectory(prefix="andino_rl_scene_") as scene_dir:
            MujocoEnv.__init__(
                self,
                str(xml_file) if xml_file else str(render_scene_xml(Path(scene_dir))),
                frame_skip,
                observation_space=observation_space,
                default_camera_config=DEFAULT_CAMERA_CONFIG,
                **kwargs,
            )

        # The costmap comes from the planner grid, so the LiDAR's 360 rangefinders are never read;
        # evaluating them takes most of the physics time.
        self.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_SENSOR  # type: ignore # pylint: disable=no-member

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        self._chassis_id = self.model.body("chassis").id

        self._lidar_height = self._lidar_height_at_reset()
        self._static_obstacles: list[tuple[float, float, float, float]] = []
        self._static_obstacle_names: list[str] = []
        self._load_static_obstacles(xml_file)

        self._sampled_spawn_x: float = 0.0
        self._sampled_spawn_y: float = 0.0

        # Populated by reset_model(), which MujocoEnv calls before any step().
        self.path: np.ndarray = np.empty((0, 2), dtype=np.float64)
        self.init_dist: float = 0.0
        self.last_path_idx: int = 0
        self._step_count: int = 0
        self._last_arc_m: float = 0.0
        self._prev_arc_continuous: float = 0.0
        self._prev_dist_goal: float = 0.0
        self._cached_path_proj: tuple[float, int, float] | None = None

        self._path_length: float = (
            self._fixed_path_length
            if self._fixed_path_length is not None
            else float(self.MAX_PATH_LENGTH)
        )

        # Pristine snapshots so domain randomization stays bounded across resets.
        self._geom_friction0 = self.model.geom_friction.copy()
        self._body_mass0 = self.model.body_mass.copy()

        self._path_step_m = PATH_SPACING

        self._grid_planner = GridPlanner()
        self._last_action = np.zeros(2, dtype=np.float32)
        self._vel_history: deque[np.ndarray] = deque(
            [np.zeros(2, dtype=np.float32) for _ in range(self.VELOCITY_HISTORY_LEN)],
            maxlen=self.VELOCITY_HISTORY_LEN,
        )
        self._measured_vel: deque[np.ndarray] = deque(
            [np.zeros(2, dtype=np.float32) for _ in range(self.OBS_VEL_LAG_MAX + 1)],
            maxlen=self.OBS_VEL_LAG_MAX + 1,
        )
        self._action_history: deque[np.ndarray] = deque(
            [np.zeros(2, dtype=np.float32) for _ in range(self.ACTION_HISTORY_LEN)],
            maxlen=self.ACTION_HISTORY_LEN,
        )
        self.obs_positions: list[tuple[float, float]] = []
        self.unplanned_obs_positions: list[tuple[float, float]] = []
        self._corridor_blocked = 0.0
        self._prev_heading_err = 0.0
        self._live_render = bool(live_render)
        self._viewer = None

        # Body-frame sample points (i = forward, j = left) of the costmap patch.
        patch_coords = np.linspace(
            -self.PATCH_FOV / 2.0, self.PATCH_FOV / 2.0, self.PATCH_SIZE, dtype=np.float32
        )
        self._patch_bx, self._patch_by = np.meshgrid(patch_coords, patch_coords, indexing="ij")

        # Per-episode domain-randomization / replanning state (sampled in reset_model()).
        self._replan_period = int(self.REPLAN_PERIOD_RANGE[1])
        self._act_dv_max = self.MAX_LINEAR_VEL
        self._act_dw_max = self.MAX_ANGULAR_VEL
        self._act_latency = 0
        self._act_scale = np.ones(2, dtype=np.float32)
        self._obs_vel_lag = 0
        self._act_buffer: list[np.ndarray] = []
        self._applied_action = np.zeros(2, dtype=np.float32)

    def _lidar_height_at_reset(self) -> float:
        """World z of the LiDAR scan plane once the robot has settled on its wheels.

        Simulated on a scratch ``MjData`` from the ``reset_model()`` spawn (upright, chassis at
        z = 0) with zero controls, so it tracks the model's wheel and suspension geometry.
        """
        data = mujoco.MjData(self.model)  # type: ignore # pylint: disable=no-member
        data.qpos[:] = self.init_qpos
        data.qpos[2] = 0.0
        data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        settle_steps = round(self.LIDAR_SETTLE_TIME / float(self.model.opt.timestep))
        for _ in range(settle_steps):
            mujoco.mj_step(self.model, data)  # type: ignore # pylint: disable=no-member
        mujoco.mj_kinematics(self.model, data)  # type: ignore # pylint: disable=no-member
        return float(data.site("lidar-001").xpos[2])

    def _load_static_obstacles(self, xml_file: str | None) -> None:
        """Keep the scene's wall_* / box_* geoms that cross the LiDAR scan plane."""
        for i in range(self.model.ngeom):
            name = self.model.geom(i).name
            if not name.startswith(("wall_", "box_")):
                continue
            pos = self.model.geom_pos[i]
            size = self.model.geom_size[i]
            if pos[2] - size[2] <= self._lidar_height <= pos[2] + size[2]:
                self._static_obstacles.append((pos[0], pos[1], size[0], size[1]))
                self._static_obstacle_names.append(name)
        if not self._static_obstacles:
            raise ValueError(
                f"No wall_*/box_* geom crosses the LiDAR scan plane (z={self._lidar_height:.3f} m)"
                f" in {xml_file or 'the default scene'}; the training costmap would be empty."
            )

    @property
    def chassis_pos(self) -> np.ndarray:
        """Return the 2-D (x, y) world position of the chassis."""
        return self.data.xpos[self._chassis_id][:2].copy()

    @property
    def chassis_yaw(self) -> float:
        """Return the chassis yaw angle in radians, derived from its quaternion."""
        w, x, y, z = self.data.xquat[self._chassis_id]
        return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))

    @property
    def curr_dist_goal(self) -> float:
        """Return the Euclidean distance from the chassis to the path goal."""
        return float(np.linalg.norm(self.chassis_pos - self.path[-1]))

    @property
    def _forward_speed(self) -> float:
        """Signed chassis forward (body-x) speed in m/s."""
        yaw = self.chassis_yaw
        vx, vy = self.data.qvel[0:2]
        return float(np.cos(yaw) * vx + np.sin(yaw) * vy)

    @property
    def yaw_err(self) -> float:
        """Signed difference between the goal heading and the chassis heading (radians)."""
        d = self._goal_yaw - self.chassis_yaw
        return float(np.arctan2(np.sin(d), np.cos(d)))

    def set_goal_tolerances(self, pos: float, yaw: float) -> None:
        """Set the goal-checker xy and yaw tolerances (called by the curriculum)."""
        self._pos_tol = float(pos)
        self._yaw_tol = float(yaw)

    def set_goal_yaw_range(self, yaw_range: float) -> None:
        """Set the spread of the sampled goal heading around the path-end tangent."""
        self._goal_yaw_range = float(yaw_range)

    def set_max_path_length(self, max_len: float) -> None:
        """Set the upper bound of the sampled path length (called by the curriculum)."""
        self._max_path_length = float(max_len)

    def set_spawn_yaw(self, yaw: float) -> None:
        """Set the spawn yaw noise range (called by the curriculum)."""
        self._spawn_yaw = float(yaw)

    def set_cte_terminate(self, cte: float) -> None:
        """Set the cross-track error termination threshold (called by the curriculum)."""
        self._cte_terminate = float(cte)

    def set_obstacles_level(self, level: float) -> None:
        """Set the obstacle curriculum level (called by the curriculum)."""
        self._obstacles_level = int(level)

    def set_smoothness_weight(self, weight: float) -> None:
        """Set the action-smoothness penalty weight (called by the curriculum)."""
        self._smoothness_weight = float(weight)

    def set_curriculum_level(self, level: float) -> None:
        """Track the curriculum level and ramp actuation-DR intensity 0->1 over the DR levels."""
        self._curriculum_level = int(level)
        lo = self._actuation_dr_from_level
        hi = max(self._actuation_dr_full_level, lo + 1)
        self._act_intensity = float(np.clip((self._curriculum_level - lo) / (hi - lo), 0.0, 1.0))

    def _in_goal_pose(self) -> bool:
        """True when the chassis is inside both goal tolerances."""
        return self.curr_dist_goal < self._pos_tol and abs(self.yaw_err) < self._yaw_tol

    def _goal_reached(self) -> bool:
        """Nav2 ``SimpleGoalChecker`` with ``stateful: true``: latch xy, then check only yaw."""
        if not self._goal_xy_latched and self.curr_dist_goal < self._pos_tol:
            self._goal_xy_latched = True
        return self._goal_xy_latched and abs(self.yaw_err) < self._yaw_tol

    def _terminal_goal_bonus(self, v_fwd: float, omega: float) -> float:
        """Terminal bonus, discounted by the larger of normalized linear and angular speed."""
        speed = max(abs(v_fwd) / self.MAX_LINEAR_VEL, abs(omega) / self.MAX_ANGULAR_VEL)
        return self.TERMINAL_GOAL_BONUS * (1.0 - self.ARRIVAL_SPEED_DISCOUNT * min(1.0, speed))

    def _angular_overspeed_penalty(self, omega: float, yaw_err: float, dist_goal: float) -> float:
        """Goal-zone penalty for turning faster than a limit proportional to the yaw error."""
        if dist_goal >= self.GOAL_ZONE_RADIUS:
            return 0.0
        w_limit = min(self.MAX_ANGULAR_VEL, self.YAW_SETTLE_GAIN * abs(yaw_err))
        scale = 1.0 - float(np.clip(dist_goal / self.GOAL_ZONE_RADIUS, 0.0, 1.0))
        excess = max(0.0, abs(omega) - w_limit)
        return -self.ANG_OVERSPEED_WEIGHT * scale * excess / self.MAX_ANGULAR_VEL

    def _update_episode_budget(self, seg_len: float) -> None:
        """Size the step limit from path length, a full turn and obstacles (unless pinned)."""
        if not self._auto_episode_budget:
            return
        dt_step = float(self.model.opt.timestep) * float(self.frame_skip)
        travel_steps = seg_len / (0.6 * self.MAX_LINEAR_VEL) / dt_step
        rotate_steps = (2.0 * np.pi) / (0.6 * self.MAX_ANGULAR_VEL) / dt_step
        obstacle_headroom = len(self.obs_positions) * self.OBSTACLE_STEP_ALLOWANCE
        budget = int(1.3 * (travel_steps + rotate_steps) + 150 + obstacle_headroom)
        self._max_episode_steps = min(self.MAX_EPISODE_STEPS, max(300, budget))

    def _sample_path_length(self) -> float:
        """Target length for the next sampled path (pinned, or uniform up to the curriculum max)."""
        if self._fixed_path_length is not None:
            return float(self._fixed_path_length)
        if self._max_path_length <= self._initial_path_length:
            return self._max_path_length
        return float(self.np_random.uniform(self._initial_path_length, self._max_path_length))

    def reset_model(self):
        """Reset the environment to a new starting state."""
        self._cached_path_proj = None
        self.obs_positions = []
        self.unplanned_obs_positions = []
        self._corridor_blocked = 0.0
        self._path_length = self._sample_path_length()

        if self._randomize:
            self._apply_domain_randomization()

        self.path = self._sample_path()
        if self._obstacles_level > 0:
            self._inject_unplanned_obstacles(self.path)

        seg_len = float(np.linalg.norm(np.diff(self.path, axis=0), axis=1).sum())
        self._path_length = seg_len

        self._update_episode_budget(seg_len)

        start_yaw = path_tangent_yaw(self.path, 0)

        spawn_x = self._sampled_spawn_x
        spawn_y = self._sampled_spawn_y

        # Spawn yaw noise is a multiple of 45 deg within +-spawn_yaw.
        if self._spawn_yaw == 0.0:
            yaw_noise = 0.0
        else:
            available_multipliers = []
            for k in [-4, -3, -2, -1, 0, 1, 2, 3, 4]:
                angle_val = k * (np.pi / 4.0)
                if abs(angle_val) <= self._spawn_yaw + 1e-5:
                    available_multipliers.append(k)

            if len(available_multipliers) > 0:
                k = self.np_random.choice(available_multipliers)
                yaw_noise = k * (np.pi / 4.0)
            else:
                yaw_noise = float(self.np_random.uniform(-self._spawn_yaw, self._spawn_yaw))

        spawn_yaw = start_yaw + yaw_noise

        self.data.qpos[0] = spawn_x
        self.data.qpos[1] = spawn_y
        self.data.qpos[2] = 0.0

        self.data.qpos[3] = np.cos(spawn_yaw / 2.0)
        self.data.qpos[4] = 0.0
        self.data.qpos[5] = 0.0
        self.data.qpos[6] = np.sin(spawn_yaw / 2.0)

        mujoco.mj_forward(self.model, self.data)  # type: ignore # pylint: disable=no-member

        self.init_dist = float(np.linalg.norm(self.chassis_pos - self.path[-1]))
        self._prev_dist_goal = self.init_dist
        self._goal_yaw = self._sample_goal_yaw()
        self._goal_xy_latched = False
        self.last_path_idx = 0
        self._last_arc_m = 0.0
        _, seg0, t0 = self._path_projection()
        self._prev_arc_continuous = (seg0 + t0) * self._path_step_m
        p0, p1 = self.path[seg0], self.path[min(seg0 + 1, len(self.path) - 1)]
        path_yaw0 = float(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
        yaw0 = self.chassis_yaw
        self._prev_heading_err = abs(
            float(np.arctan2(np.sin(path_yaw0 - yaw0), np.cos(path_yaw0 - yaw0)))
        )
        self._step_count = 0
        self._last_action.fill(0.0)
        self._vel_history = deque(
            [np.zeros(2, dtype=np.float32) for _ in range(self.VELOCITY_HISTORY_LEN)],
            maxlen=self.VELOCITY_HISTORY_LEN,
        )
        self._measured_vel = deque(
            [np.zeros(2, dtype=np.float32) for _ in range(self.OBS_VEL_LAG_MAX + 1)],
            maxlen=self.OBS_VEL_LAG_MAX + 1,
        )
        self._action_history = deque(
            [np.zeros(2, dtype=np.float32) for _ in range(self.ACTION_HISTORY_LEN)],
            maxlen=self.ACTION_HISTORY_LEN,
        )

        self._replan_period = int(self.np_random.integers(*self.REPLAN_PERIOD_RANGE))
        # Draw only when DR is enabled, so runs with DR disabled keep their seeded RNG stream.
        self._act_dr_active = (
            self._actuation_dr and float(self.np_random.random()) >= self.ACT_DR_OFF_PROB
        )
        if self._act_dr_active:
            self._act_dv_max = float(self.np_random.uniform(*self.ACT_DV_MAX_RANGE))
            self._act_dw_max = float(self.np_random.uniform(*self.ACT_DW_MAX_RANGE))
            self._act_latency = int(self.np_random.integers(0, self.ACT_LATENCY_MAX + 1))
            self._act_scale = self.np_random.uniform(*self.ACT_SCALE_RANGE, size=2).astype(
                np.float32
            )
            self._obs_vel_lag = int(self.np_random.integers(0, self.OBS_VEL_LAG_MAX + 1))
        else:
            self._act_latency = 0
            self._act_scale = np.ones(2, dtype=np.float32)
            self._obs_vel_lag = 0
        self._act_buffer = [np.zeros(2, dtype=np.float32) for _ in range(self._act_latency + 1)]
        self._applied_action = np.zeros(2, dtype=np.float32)

        return self._get_obs()

    def _apply_actuation_dr(self, action: np.ndarray) -> np.ndarray:
        """Perturb the commanded action with latency, rate limit, scale and noise."""
        self._act_buffer.append(action.astype(np.float32).copy())
        delayed = self._act_buffer.pop(0)

        dv = self._act_dv_max / self.MAX_LINEAR_VEL
        dw = self._act_dw_max / self.MAX_ANGULAR_VEL
        a0 = float(np.clip(delayed[0], self._applied_action[0] - dv, self._applied_action[0] + dv))
        a1 = float(np.clip(delayed[1], self._applied_action[1] - dw, self._applied_action[1] + dw))

        applied = np.array([a0, a1], dtype=np.float32) * self._act_scale
        applied = applied + self.np_random.normal(0.0, self.ACT_NOISE_STD, size=2).astype(
            np.float32
        )
        applied = np.clip(applied, -1.0, 1.0)
        applied = action.astype(np.float32) + self._act_intensity * (applied - action)
        applied = np.clip(applied, -1.0, 1.0).astype(np.float32)
        self._applied_action = applied.copy()
        return applied

    def _replan_path(self) -> None:
        """Replan with A* from the current pose to the fixed goal; keep the old path on failure."""
        pos = self.chassis_pos
        goal = self.path[-1]

        # Unplanned obstacles stay hidden from A*.
        if self.unplanned_obs_positions:
            planned_obs = [p for p in self.obs_positions if p not in self.unplanned_obs_positions]
            self._rebuild_grid(planned_obs)

        new_path = self._plan(float(pos[0]), float(pos[1]), float(goal[0]), float(goal[1]))

        if self.unplanned_obs_positions:
            self._rebuild_grid(self.obs_positions)

        if new_path is None:
            return

        self.path = new_path
        self._path_length = float(np.linalg.norm(np.diff(new_path, axis=0), axis=1).sum())
        self.last_path_idx = 0
        # Nav2 resets the goal checker on every new plan.
        self._goal_xy_latched = False
        # Re-seed the progress trackers against the new path.
        self._cached_path_proj = None
        _, seg0, t0 = self._path_projection()
        self._prev_arc_continuous = (seg0 + t0) * self._path_step_m
        self._last_arc_m = self._prev_arc_continuous
        self._prev_dist_goal = self.curr_dist_goal
        p0, p1 = self.path[seg0], self.path[min(seg0 + 1, len(self.path) - 1)]
        path_yaw0 = float(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
        yaw0 = self.chassis_yaw
        self._prev_heading_err = abs(
            float(np.arctan2(np.sin(path_yaw0 - yaw0), np.cos(path_yaw0 - yaw0)))
        )

    def _task_progress(self) -> float:
        """Fraction of the planned path completed (for logging/eval)."""
        return float(np.clip(self._last_arc_m / max(1e-6, self._path_length), 0.0, 1.0))

    def step(  # type: ignore[override]
        self, action: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Apply a normalized [v, w] action and advance one control step."""
        self._cached_path_proj = None
        action = np.asarray(action, dtype=np.float32)

        # Smoothness and action history use the raw policy action; DR only affects the wheels.
        action_diff = np.abs(action - self._last_action)
        smooth_w = self._smoothness_weight
        if self.curr_dist_goal < self.GOAL_ZONE_RADIUS:
            smooth_w *= self.GOAL_ZONE_SMOOTH_MULT
        smoothness_penalty = float(-smooth_w * np.mean(action_diff))
        self._last_action = action.copy()
        self._action_history.append(action.astype(np.float32).copy())

        use_dr = self._act_dr_active and self._act_intensity > 0.0
        applied = self._apply_actuation_dr(action) if use_dr else action
        v_cmd = float(applied[0]) * self.MAX_LINEAR_VEL
        w_cmd = float(applied[1]) * self.MAX_ANGULAR_VEL

        right_wheel = (v_cmd + w_cmd * self.BASELINE / 2.0) / self.WHEEL_RADIUS
        left_wheel = (v_cmd - w_cmd * self.BASELINE / 2.0) / self.WHEEL_RADIUS
        ctrl = np.array([right_wheel, left_wheel], dtype=np.float64)

        self.do_simulation(ctrl, self.frame_skip)
        self._step_count += 1

        v_fwd_norm = float(self._forward_speed / self.MAX_LINEAR_VEL)
        w_norm = float(self.data.qvel[5] / self.MAX_ANGULAR_VEL)
        self._measured_vel.append(np.array([v_fwd_norm, w_norm], dtype=np.float32))
        observed_vel = self._measured_vel[-1]
        if use_dr:
            lagged = self._measured_vel[-1 - self._obs_vel_lag]
            observed_vel = (
                observed_vel
                + self._act_intensity * (lagged - observed_vel)
                + self.np_random.normal(0.0, self.OBS_VEL_NOISE_STD * self._act_intensity, size=2)
            )
        self._vel_history.append(np.clip(observed_vel, -1.0, 1.0).astype(np.float32))

        # Periodic replanning (as Nav2's global planner). Inside the goal zone the path is kept,
        # but Nav2 still resets the goal checker on the new plan.
        if (
            self._replan_enabled
            and self._curriculum_level >= self._replan_from_level
            and self._step_count % self._replan_period == 0
        ):
            if self.curr_dist_goal > self.GOAL_ZONE_RADIUS:
                self._replan_path()
            else:
                self._goal_xy_latched = False

        obs = self._get_obs()

        reached_goal = self._goal_reached()
        cte_val, _, _ = self._path_projection()
        effective_cte = (
            max(self._cte_terminate, 0.7)
            if (self._obstacles_level > 0 and self._corridor_blocked > 0.3)
            else self._cte_terminate
        )
        off_track = abs(cte_val) > effective_cte

        reward, reward_info = self.reward(self._in_goal_pose())
        collision = self._obstacles_level > 0 and not reached_goal and self._is_collision()
        if collision:
            reward -= self.COLLISION_PENALTY
        reward += smoothness_penalty
        reward_info["reward_smoothness"] = smoothness_penalty
        reward_info["reward_total"] = reward
        cte_now = reward_info["_cte"]
        terminated = reached_goal or off_track or collision
        truncated = self._step_count >= self._max_episode_steps

        terminal_bonus = (
            self._terminal_goal_bonus(self._forward_speed, float(self.data.qvel[5]))
            if reached_goal
            else 0.0
        )
        reward += terminal_bonus

        term_reason = (
            "goal"
            if reached_goal
            else "collision"
            if collision
            else "off_track"
            if off_track
            else "timeout"
            if truncated
            else ""
        )
        info = {
            **{k: v for k, v in reward_info.items() if not k.startswith("_")},
            "reward_terminal_goal": terminal_bonus,
            "reached_goal": reached_goal,
            "curr_dist": self.curr_dist_goal,
            "yaw_err": self.yaw_err,
            "cte": cte_now,
            "progress_frac": self._task_progress(),
            "path_length": self._path_length,
            "term_reason": term_reason,
            "obstacles_active": len(self.obs_positions),
        }

        if self._live_render:
            if self._viewer is None:
                try:
                    from mujoco import viewer

                    self._viewer = viewer.launch_passive(self.model, self.data)
                except Exception as exc:  # pragma: no cover
                    print(f"[AndinoEnv] Warning: Could not initialize live viewer: {exc}")
                    self._live_render = False
            if self._viewer is not None and self._viewer.is_running():
                self._viewer.sync()

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    def reward(self, in_goal_pose: bool = False) -> tuple[float, dict]:  # pylint: disable=too-many-locals
        """Return the dense reward and its per-component breakdown for the current state."""
        cte, seg_idx, seg_t = self._path_projection()

        path_yaw = path_tangent_yaw(self.path, seg_idx)
        yaw = self.chassis_yaw
        rel_path_yaw = float(np.arctan2(np.sin(path_yaw - yaw), np.cos(path_yaw - yaw)))
        v_fwd = self._forward_speed

        dt_step = float(self.model.opt.timestep) * float(self.frame_skip)
        ds_max = self.MAX_LINEAR_VEL * dt_step
        curr_arc_continuous = (seg_idx + seg_t) * self._path_step_m
        delta_s = curr_arc_continuous - self._prev_arc_continuous
        ds_norm = float(np.clip(delta_s / max(ds_max, 1e-9), -1.0, 1.0))

        self._prev_arc_continuous = curr_arc_continuous
        self._last_arc_m = max(self._last_arc_m, curr_arc_continuous)
        self.last_path_idx = max(self.last_path_idx, seg_idx)

        v_norm = float(np.clip(v_fwd / self.MAX_LINEAR_VEL, 0.0, 1.0))
        cte_norm = float(np.clip(abs(cte) / self.CTE_NORM, 0.0, 1.0))
        heading_norm = float(abs(rel_path_yaw) / np.pi)
        goal_yaw_norm = float(abs(self.yaw_err) / np.pi)

        # Path-following terms fade out inside the goal zone.
        blend = float(np.clip(self.curr_dist_goal / self.GOAL_ZONE_RADIUS, 0.0, 1.0))

        # Progress and speed are only earned while facing forward along the path.
        in_goal_zone = self.curr_dist_goal < self.GOAL_ZONE_RADIUS
        forward_align = max(0.0, float(np.cos(rel_path_yaw)))

        r_transit = -self.TRANSIT_STEP_PENALTY if not in_goal_pose else 0.0

        # With the forward corridor blocked, relax tracking terms and reward maneuvering.
        if self._obstacles_level > 0 and self._corridor_blocked > 0.3:
            block_factor = max(0.1, 1.0 - getattr(self, "_corridor_blocked", 0.0))
            effective_align = max(0.5, forward_align) if forward_align > 0.0 else 0.0
            omega_abs = abs(float(self.data.qvel[5])) / self.MAX_ANGULAR_VEL
            r_avoid = (
                self.AVOID_INCENTIVE_WEIGHT
                * float(np.clip(omega_abs + 0.5 * v_norm, 0.0, 1.0))
                * self._corridor_blocked
            )
        else:
            block_factor = 1.0
            effective_align = forward_align
            r_avoid = 0.0

        # Speed is only rewarded on-center, in clear space and in gentle turns.
        omega_raw = abs(float(self.data.qvel[5]))
        omega_norm = float(np.clip(omega_raw / self.MAX_ANGULAR_VEL, 0.0, 1.0))
        track_gate = max(0.0, 1.0 - cte_norm)
        clearance_gate = max(0.2, 1.0 - getattr(self, "_corridor_blocked", 0.0))
        turn_gate = max(0.0, 1.0 - omega_norm)
        speed_gate = track_gate * clearance_gate * turn_gate

        r_spin = (
            -self.SPIN_PENALTY_WEIGHT
            * float(np.clip(v_norm, 0.0, 1.0))
            * float(max(0.0, omega_norm - 0.5))
        )

        r_progress = blend * self.PROGRESS_WEIGHT * ds_norm * effective_align
        r_speed = blend * self.SPEED_WEIGHT * v_norm * effective_align * speed_gate
        r_cte = blend * -self.CTE_WEIGHT * cte_norm * block_factor
        r_heading = blend * -self.HEADING_WEIGHT * heading_norm * block_factor

        dt_step = float(self.model.opt.timestep) * float(self.frame_skip)
        d_theta_max = self.MAX_ANGULAR_VEL * dt_step
        curr_heading_err = abs(rel_path_yaw)
        d_heading = (self._prev_heading_err - curr_heading_err) / max(d_theta_max, 1e-9)
        r_heading_align = blend * self.HEADING_ALIGN_WEIGHT * float(np.clip(d_heading, -1.0, 1.0))
        self._prev_heading_err = curr_heading_err

        r_backward_drive = 0.0
        if not in_goal_zone and np.cos(rel_path_yaw) < 0.0 < v_fwd:
            cos_back = float(np.clip(-np.cos(rel_path_yaw), 0.0, 1.0))
            r_backward_drive = (
                -self.BACKWARD_DRIVE_WEIGHT * float(np.clip(v_norm, 0.0, 1.0)) * cos_back
            )

        r_goal_approach = 0.0
        r_dock_potential = 0.0
        if in_goal_zone:
            ds_max = self.MAX_LINEAR_VEL * float(self.model.opt.timestep) * float(self.frame_skip)
            d_close = (self._prev_dist_goal - self.curr_dist_goal) / max(ds_max, 1e-9)
            r_goal_approach = self.GOAL_APPROACH_WEIGHT * float(np.clip(d_close, -1.0, 1.0))
            r_dock_potential = self.DOCK_POTENTIAL_WEIGHT * float(np.clip(d_close, -1.0, 1.0))

        goal_yaw_norm = float(abs(self.yaw_err) / np.pi)
        r_goal_yaw = -(1.0 - blend) * self.GOAL_YAW_WEIGHT * goal_yaw_norm
        r_goal_hold = self.GOAL_HOLD_WEIGHT if in_goal_pose else 0.0

        r_overspeed = 0.0
        if in_goal_zone:
            v_limit = self.MAX_LINEAR_VEL * float(
                np.clip(self.curr_dist_goal / self.GOAL_ZONE_RADIUS, 0.0, 1.0)
            )
            overspeed = max(0.0, abs(v_fwd) - v_limit)
            r_overspeed = -self.OVERSPEED_WEIGHT * (overspeed / self.MAX_LINEAR_VEL)
        r_ang_overspeed = self._angular_overspeed_penalty(
            float(self.data.qvel[5]), self.yaw_err, self.curr_dist_goal
        )

        self._prev_dist_goal = self.curr_dist_goal

        # Clearance shaping is only active at the obstacle curriculum levels.
        if self._obstacles_level > 0:
            footprint_cost = self._footprint_cost()
            excess = max(0.0, footprint_cost - self.CLEARANCE_DEADZONE)
            r_clearance = -self.CLEARANCE_WEIGHT * excess
            if in_goal_zone:
                # Allow docking at goals near walls.
                r_clearance *= float(np.clip(blend, 0.2, 1.0))
        else:
            footprint_cost = 0.0
            r_clearance = 0.0

        total = float(
            r_progress
            + r_speed
            + r_cte
            + r_heading
            + r_goal_approach
            + r_dock_potential
            + r_goal_yaw
            + r_goal_hold
            + r_overspeed
            + r_ang_overspeed
            + r_clearance
            + r_transit
            + r_avoid
            + r_heading_align
            + r_backward_drive
            + r_spin
        )

        return total, {
            "reward_total": total,
            "reward_progress": r_progress,
            "reward_speed": r_speed,
            "reward_cte": r_cte,
            "reward_heading": r_heading,
            "reward_heading_align": r_heading_align,
            "reward_backward_drive": r_backward_drive,
            "reward_spin": r_spin,
            "reward_goal_approach": r_goal_approach,
            "reward_dock_potential": r_dock_potential,
            "reward_goal_yaw": r_goal_yaw,
            "reward_goal_hold": r_goal_hold,
            "reward_overspeed": r_overspeed,
            "reward_ang_overspeed": r_ang_overspeed,
            "reward_clearance": r_clearance,
            "reward_transit": r_transit,
            "reward_avoid": r_avoid,
            "_footprint_cost": footprint_cost,
            "_cte": cte,
        }

    def _grid_cost_at_body(self, bx: float, by: float) -> float:
        """Inflation cost [0,1] at a body-frame point (x forward, y left). OOB => 1.0 (blocked)."""
        yaw = self.chassis_yaw
        c, s = np.cos(yaw), np.sin(yaw)
        px, py = self.chassis_pos
        wx = px + c * bx - s * by
        wy = py + s * bx + c * by
        gx, gy = self._grid_planner.world_to_grid(wx, wy)
        grid = self._grid_planner.grid
        if 0 <= gy < grid.shape[0] and 0 <= gx < grid.shape[1]:
            return float(grid[gy, gx])
        return 1.0

    def _local_costmap_patch(self) -> np.ndarray:
        """Sample the body-frame costmap patch (out-of-grid = 1.0) and update ``_corridor_blocked``."""
        yaw = self.chassis_yaw
        c, s = np.cos(yaw), np.sin(yaw)
        px, py = self.chassis_pos

        wx = px + c * self._patch_bx - s * self._patch_by
        wy = py + s * self._patch_bx + c * self._patch_by

        gx = np.floor((wx + self._grid_planner.origin_x) / self._grid_planner.resolution).astype(
            np.int32
        )
        gy = np.floor((wy + self._grid_planner.origin_y) / self._grid_planner.resolution).astype(
            np.int32
        )

        grid = self._grid_planner.grid
        rows, cols = grid.shape

        valid = (gx >= 0) & (gx < cols) & (gy >= 0) & (gy < rows)
        patch = np.ones((self.PATCH_SIZE, self.PATCH_SIZE), dtype=np.float32)
        patch[valid] = grid[gy[valid], gx[valid]]

        ahead_mask = (
            (self._patch_bx > 0.1) & (self._patch_bx < 0.8) & (np.abs(self._patch_by) < 0.25)
        )
        self._corridor_blocked = float(np.max(patch[ahead_mask])) if np.any(ahead_mask) else 0.0

        return patch

    def _is_collision(self) -> bool:
        """True if the chassis-center cell is inscribed or lethal (Nav2 cost >= 253)."""
        return self._grid_cost_at_body(0.0, 0.0) >= self.COLLISION_COST

    def _footprint_cost(self) -> float:
        """Max inflation cost under the robot footprint (center + ring at ROBOT_RADIUS)."""
        cost = self._grid_cost_at_body(0.0, 0.0)
        for k in range(8):
            a = k * (np.pi / 4.0)
            cost = max(
                cost,
                self._grid_cost_at_body(
                    self.ROBOT_RADIUS * np.cos(a), self.ROBOT_RADIUS * np.sin(a)
                ),
            )
        return float(cost)

    def _get_obs(self) -> dict[str, np.ndarray]:
        """Assemble the Dict observation (24-D state and (1, 16, 16) costmap patch)."""
        yaw = self.chassis_yaw
        R = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])

        pos = self.chassis_pos
        cte, closest_idx, _ = self._path_projection()
        progress_ptr = max(self.last_path_idx, closest_idx)
        remaining = self.path[progress_ptr:]
        wp_obs: list[float] = []
        if len(remaining) > 0:
            dists_ahead = np.linalg.norm(remaining - pos, axis=1)
            for d_target in self.LOOKAHEADS:
                ahead = np.where(dists_ahead >= d_target)[0]
                wp = remaining[ahead[0]] if len(ahead) > 0 else remaining[-1]
                local = R @ (wp - pos)
                wp_obs.extend(local / self.WAYPOINT_NORM)
        else:
            wp_obs = [0.0] * (2 * len(self.LOOKAHEADS))

        path_yaw = path_tangent_yaw(self.path, closest_idx)
        rel_path_yaw = float(np.arctan2(np.sin(path_yaw - yaw), np.cos(path_yaw - yaw))) / np.pi

        signed_cte_norm = float(np.clip(cte / self.CTE_NORM, -1.0, 1.0))

        dist_goal = float(np.clip(self.curr_dist_goal / 5.0, 0.0, 1.0))
        dist_goal_zone = float(np.clip(self.curr_dist_goal / self.GOAL_ZONE_RADIUS, 0.0, 1.0))

        goal_yaw_err = self._goal_yaw - yaw
        goal_yaw_sin = float(np.sin(goal_yaw_err))
        goal_yaw_cos = float(np.cos(goal_yaw_err))

        # Newest first: [v_t, w_t, v_t-1, w_t-1, ...] and [a_t-1, a_t-2, a_t-3].
        vel_history = np.concatenate(list(reversed(self._vel_history))).astype(np.float32)
        act_history = np.concatenate(list(reversed(self._action_history))).astype(np.float32)

        state_vec = np.concatenate(
            [
                vel_history,
                wp_obs,
                [
                    rel_path_yaw,
                    signed_cte_norm,
                    dist_goal,
                    dist_goal_zone,
                    goal_yaw_sin,
                    goal_yaw_cos,
                ],
                act_history,
            ]
        ).astype(np.float32)

        patch_2d = self._local_costmap_patch()
        return {
            "state": state_vec,
            "costmap": patch_2d[np.newaxis, ...].astype(np.float32),
        }

    def _path_projection(self) -> tuple[float, int, float]:
        """Project chassis onto the path. Returns (signed_cte_m, seg_idx, t∈[0,1] along segment)."""
        if self._cached_path_proj is not None:
            return self._cached_path_proj
        pos = self.chassis_pos
        dists = np.linalg.norm(self.path - pos, axis=1)
        idx_grid = int(np.argmin(dists))
        n = len(self.path)

        candidates = []
        if idx_grid > 0:
            candidates.append(idx_grid - 1)

        if idx_grid < n - 1:
            candidates.append(idx_grid)

        best_d = float("inf")
        best: tuple[float, int, float] = (float(dists[idx_grid]), idx_grid, 0.0)
        for seg_start in candidates:
            a = self.path[seg_start]
            b = self.path[seg_start + 1]

            ab = b - a
            ab_norm_sq = float(np.dot(ab, ab))

            if ab_norm_sq < 1e-12:
                continue

            t = float(np.dot(pos - a, ab) / ab_norm_sq)
            t = max(0.0, min(1.0, t))
            proj = a + t * ab
            d = float(np.linalg.norm(pos - proj))

            if d < best_d:
                best_d = d
                cross = ab[0] * (pos[1] - a[1]) - ab[1] * (pos[0] - a[0])
                signed_d = d if cross >= 0 else -d
                best = (signed_d, seg_start, t)

        self._cached_path_proj = best
        return best

    def _is_clear(self, x: float, y: float) -> bool:
        """True if (x, y) is in-bounds and outside the inflation radius of every obstacle."""
        g = self._grid_planner
        gx, gy = g.world_to_grid(x, y)
        if not (0 <= gy < g.rows and 0 <= gx < g.cols):
            return False
        return bool(g.grid[gy, gx] == 0.0)

    def _sample_clear_point(
        self, x_lo: float, x_hi: float, y_lo: float, y_hi: float, tries: int = 40
    ) -> tuple[float, float] | None:
        """Rejection-sample a uniform point in the box that has obstacle clearance (else None)."""
        for _ in range(tries):
            x = float(self.np_random.uniform(x_lo, x_hi))
            y = float(self.np_random.uniform(y_lo, y_hi))
            if self._is_clear(x, y):
                return x, y
        return None

    def _sample_goal_yaw(self) -> float:
        """Goal heading = path-end tangent, optionally spread by the curriculum yaw range."""
        yaw = path_tangent_yaw(self.path, len(self.path) - 1)
        if self._goal_yaw_range > 0.0:
            half = self._goal_yaw_range / 2.0
            yaw += float(self.np_random.uniform(-half, half))

        return float(np.arctan2(np.sin(yaw), np.cos(yaw)))

    def _rebuild_grid(self, extra_obstacles: list[tuple[float, float]]) -> None:
        """Reset the planner grid to the static obstacles plus the given injected ones, then inflate."""
        self._grid_planner.reset_grid()
        for sx, sy, hx, hy in self._static_obstacles:
            self._grid_planner.add_box_obstacle(sx, sy, hx, hy)
        for ox, oy in extra_obstacles:
            self._grid_planner.add_obstacle(ox, oy, radius=self.OBSTACLE_RADIUS)
        self._grid_planner.inflate()

    def _inject_path_obstacles(self, path: np.ndarray) -> np.ndarray:
        """Place planned obstacles on the path that A* reroutes around; return the final path.

        Obstacle level N places N - 1 planned obstacles (level 1 only gets the unplanned one).
        """
        n = max(0, int(self._obstacles_level) - 1)
        self.obs_positions = []
        if n <= 0 or len(path) < 20:
            return path

        start, goal = path[0].copy(), path[-1].copy()
        placed: list[tuple[float, float]] = []
        cur_path = path
        fracs = np.linspace(0.35, 0.65, n) if n > 1 else np.array([0.5])
        for frac in fracs:
            idx = int(frac * (len(cur_path) - 1))
            px, py = float(cur_path[idx][0]), float(cur_path[idx][1])
            if np.hypot(px - start[0], py - start[1]) < 0.7:
                continue
            if np.hypot(px - goal[0], py - goal[1]) < 0.7:
                continue
            gx, gy = self._grid_planner.world_to_grid(px, py)
            grid = self._grid_planner.grid
            if 0 <= gy < grid.shape[0] and 0 <= gx < grid.shape[1] and grid[gy, gx] > 0.5:
                continue
            trial = [*placed, (px, py)]
            self._rebuild_grid(trial)
            new_path = self._plan(float(start[0]), float(start[1]), float(goal[0]), float(goal[1]))
            # Keep only if the new path still passes close (not a different homotopy class).
            if new_path is not None:
                dmin = float(min(np.hypot(new_path[:, 0] - px, new_path[:, 1] - py)))
            else:
                dmin = float("inf")
            if dmin < 0.75:
                placed = trial
                cur_path = new_path
            else:
                self._rebuild_grid(placed)
        self.obs_positions = placed
        return cur_path

    def _inject_unplanned_obstacles(self, path: np.ndarray) -> None:
        """Place one obstacle on the planned path that A* never sees (only the costmap does)."""
        self.unplanned_obs_positions = []
        if self._obstacles_level <= 0 or len(path) < 20:
            return

        start, goal = path[0], path[-1]
        has_planned = len(self.obs_positions) > 0
        frac = 0.65 if has_planned else 0.50
        idx = int(frac * (len(path) - 1))
        ox, oy = float(path[idx][0]), float(path[idx][1])

        if (
            np.hypot(ox - start[0], oy - start[1]) < 0.7
            or np.hypot(ox - goal[0], oy - goal[1]) < 0.7
        ):
            return

        # Keep 1 m from planned obstacles to avoid impassable pinches.
        if any(np.hypot(ox - p[0], oy - p[1]) < 1.0 for p in self.obs_positions):
            return

        self.unplanned_obs_positions.append((ox, oy))
        all_obstacles = list(self.obs_positions) + self.unplanned_obs_positions
        self._rebuild_grid(all_obstacles)
        self.obs_positions = all_obstacles

    def _sample_path(self) -> np.ndarray:
        """Sample a clear start/goal in the room and plan an A* path (straight line on failure)."""
        max_retries = 10
        start_x, start_y = 0.0, 0.0
        goal_x, goal_y = 0.0, 0.0
        for _ in range(max_retries):
            self._rebuild_grid([])

            # Interior box 0.5 m inside the outer walls (room is [-2.5, 2.5] x [-2.0, 2.0]).
            bx_lo, bx_hi, by_lo, by_hi = -2.0, 2.0, -1.5, 1.5

            start = self._sample_clear_point(bx_lo, bx_hi, by_lo, by_hi)
            if start is None:
                continue
            spawn_x, spawn_y = start
            self._sampled_spawn_x = spawn_x
            self._sampled_spawn_y = spawn_y

            # Localization noise on the planned start (std 0.015 m, capped at 0.04 m).
            noise_x = float(np.clip(self.np_random.normal(0.0, 0.015), -0.04, 0.04))
            noise_y = float(np.clip(self.np_random.normal(0.0, 0.015), -0.04, 0.04))
            start_x = spawn_x + noise_x
            start_y = spawn_y + noise_y

            max_dist = min(self._path_length, 5.0)
            min_sep = max(0.8, 0.6 * max_dist)
            goal_pt: tuple[float, float] | None = None
            for _ in range(60):
                cand = self._sample_clear_point(bx_lo, bx_hi, by_lo, by_hi, tries=1)
                if cand is None:
                    continue
                if min_sep <= float(np.hypot(cand[0] - spawn_x, cand[1] - spawn_y)) <= max_dist:
                    goal_pt = cand
                    break
            if goal_pt is None:
                continue
            goal_x, goal_y = goal_pt

            path = self._plan(start_x, start_y, goal_x, goal_y)
            if path is not None:
                if self._obstacles_level > 0:
                    path = self._inject_path_obstacles(path)
                return path

        return process_path(np.array([[start_x, start_y], [goal_x, goal_y]]))

    def _plan(self, sx: float, sy: float, gx: float, gy: float) -> np.ndarray | None:
        """A* on the current grid, post-processed like the deployed plugin; None if unusable."""
        raw = self._grid_planner.plan_path(sx, sy, gx, gy)
        if raw is None:
            return None
        path = process_path(raw)
        return path if len(path) >= 2 else None

    def _apply_domain_randomization(self) -> None:
        """Scale sliding friction and body masses by per-episode random factors."""
        self.model.geom_friction[:] = self._geom_friction0
        self.model.body_mass[:] = self._body_mass0

        f_lo, f_hi = self._FRICTION_SCALE_RANGE
        m_lo, m_hi = self._MASS_SCALE_RANGE
        friction_scale = float(self.np_random.uniform(f_lo, f_hi))
        mass_scale = float(self.np_random.uniform(m_lo, m_hi))
        self.model.geom_friction[:, 0] *= friction_scale
        self.model.body_mass[1:] *= mass_scale

    def close(self):
        """Clean up viewer and simulation resources."""
        if getattr(self, "_viewer", None) is not None:
            with contextlib.suppress(Exception):
                self._viewer.close()
            self._viewer = None
        super().close()
