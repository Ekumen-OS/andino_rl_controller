# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared path post-processing (resample + smooth) and the C++ parity fixtures."""

import importlib.util
from pathlib import Path

import mujoco
import numpy as np
import pytest

from andino_rl.envs import AndinoEnv
from andino_rl.envs.path_processing import (
    PATH_SMOOTH_HALF_WINDOW,
    PATH_SPACING,
    PATH_TANGENT_SPAN,
    path_tangent_yaw,
    process_path,
)

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def max_lateral_deviation(path: np.ndarray, ref: np.ndarray) -> float:
    """Largest distance from a point of ``path`` to the polyline ``ref``."""
    a, b = ref[:-1], ref[1:]
    ab = b - a
    worst = 0.0
    for p in path:
        t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.einsum("ij,ij->i", ab, ab), 0.0, 1.0)
        worst = max(worst, float(np.min(np.linalg.norm(a + t[:, None] * ab - p, axis=1))))
    return worst


def test_constants():
    """Path contract constants shared with the plugin."""
    assert (PATH_SPACING, PATH_SMOOTH_HALF_WINDOW, PATH_TANGENT_SPAN) == (0.025, 4, 5)


def test_resample_uniform_spacing():
    """Points are evenly spaced along the path and the endpoints are kept."""
    out = process_path(np.array([[0, 0], [1, 0], [1, 1]], float))
    seg = np.linalg.norm(np.diff(out, axis=0), axis=1)
    # Smoothing cuts the 90-degree corner, which shortens the spacing within one window of it.
    legs = np.linalg.norm(out[:-2] - [1, 0], axis=1) > 0.15
    assert np.allclose(seg[:-1][legs], 0.025, atol=2e-3) and np.allclose(
        out[[0, -1]], [[0, 0], [1, 1]]
    )
    assert seg.min() > 0.7 * 0.025


def test_endpoints_exact():
    """Endpoints are bit-exact and the point count follows the arc length."""
    raw = np.array([[0.013, -0.2], [0.4, 0.33], [1.27, 0.1]])
    out = process_path(raw)
    assert np.array_equal(out[0], raw[0]) and np.array_equal(out[-1], raw[-1])
    assert len(out) == int(np.ceil(np.linalg.norm(np.diff(raw, axis=0), axis=1).sum() / 0.025)) + 1


def test_smoothing_cuts_staircase_less_than_one_cell():
    """Smoothing a grid staircase stays within one cell of it."""
    stair = np.array([[i * 0.05, (i // 2) * 0.05] for i in range(40)], float)
    out = process_path(stair)
    assert max_lateral_deviation(out, stair) < 0.05


def test_smoothing_window_shrinks_at_ends():
    """The averaging window shrinks symmetrically near the endpoints."""
    # Resampled: (0,0) (0.025,0) (0.05,0) (0.05,0.025) (0.05,0.05) ... (0.05,0.2), 11 points.
    out = process_path(np.array([[0, 0], [0.05, 0], [0.05, 0.2]], float))
    assert len(out) == 11
    assert out[1] == pytest.approx([0.025, 0.0])
    assert out[2] == pytest.approx([0.035, 0.015])
    assert out[5] == pytest.approx([(0.025 + 8 * 0.05) / 9, 0.025 * 28 / 9])


def test_degenerate_paths():
    """Empty, single-point and duplicate-point inputs are handled."""
    assert process_path(np.zeros((1, 2))).shape == (1, 2)
    assert len(process_path(np.array([[0, 0], [0, 0], [0.01, 0]]))) >= 2
    assert process_path(np.zeros((0, 2))).shape == (0, 2)
    assert process_path(np.zeros((3, 2))).shape == (1, 2)


def test_tangent_yaw_fixed_span_and_clamped():
    """Tangent uses a fixed index span, clamped at the path end."""
    path = process_path(np.array([[0, 0], [1, 0], [1, 1]], float))
    m = len(path)
    assert path_tangent_yaw(path, 0) == pytest.approx(0.0)
    assert path_tangent_yaw(path, m - 1) == pytest.approx(np.pi / 2)
    assert path_tangent_yaw(path, m + 10) == path_tangent_yaw(path, m - 1)
    short = np.array([[0.0, 0.0], [0.0, 0.02]])
    assert path_tangent_yaw(short, 0) == pytest.approx(np.pi / 2)
    assert path_tangent_yaw(np.zeros((1, 2)), 0) == 0.0


def _assert_processed(path: np.ndarray) -> None:
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    assert (
        len(path) >= 2 and np.all(seg < 0.03) and np.median(seg) == pytest.approx(0.025, abs=2e-3)
    )


def test_env_path_is_processed(env):
    """Reset paths are processed; spawn and goal yaw use the shared tangent."""
    env.reset(seed=0)
    _assert_processed(env.path)
    assert env._path_step_m == PATH_SPACING
    assert not hasattr(AndinoEnv, "PATH_NUM_POINTS")
    assert env.chassis_yaw == pytest.approx(path_tangent_yaw(env.path, 0), abs=1e-6)
    assert env._goal_yaw == pytest.approx(path_tangent_yaw(env.path, len(env.path) - 1))


def test_env_replan_and_obstacle_paths_are_processed():
    """Obstacle reroutes and replans also go through process_path."""
    e = AndinoEnv()
    e.set_obstacles_level(3)
    e.reset(seed=4)
    _assert_processed(e.path)
    assert e.obs_positions
    e.data.qpos[0] += 0.05
    mujoco.mj_forward(e.model, e.data)  # type: ignore # pylint: disable=no-member
    e._replan_path()
    _assert_processed(e.path)
    assert np.array_equal(e.path[0], e.chassis_pos)
    e.close()


def _load_fixture_tool():
    spec = importlib.util.spec_from_file_location(
        "make_parity_fixtures", TOOLS / "make_parity_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Observation cases come from MuJoCo rollouts; velocities differ by up to ~5e-6 across machines.
OBS_RTOL = 1e-6
OBS_ATOL = 1e-4
OBS_INT_KEYS = {"last_idx"}


def _parse_cases(text: str) -> list[list[tuple[str, list[str]]]]:
    cases: list[list[tuple[str, list[str]]]] = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        key, *values = line.split()
        if key == "case":
            cases.append([])
        cases[-1].append((key, values))
    return cases


def _assert_observation_close(generated: str, committed: str) -> None:
    stale = "observation.txt is stale; run tools/make_parity_fixtures.py"
    gen_cases, com_cases = _parse_cases(generated), _parse_cases(committed)
    assert len(gen_cases) == len(com_cases), stale
    for gen, com in zip(gen_cases, com_cases, strict=True):
        assert [k for k, _ in gen] == [k for k, _ in com], stale
        for (key, gv), (_, cv) in zip(gen, com, strict=True):
            assert len(gv) == len(cv), f"{stale} ({key} has a different value count)"
            if key == "case":
                assert gv == cv, stale
            elif key == "costmap":
                # res ox oy are floats; w, h and the Nav2 costs are integers.
                assert gv[3:] == cv[3:], f"{stale} (costmap)"
                np.testing.assert_allclose(
                    np.array(gv[:3], float), np.array(cv[:3], float), rtol=OBS_RTOL, atol=OBS_ATOL
                )
            elif key in OBS_INT_KEYS:
                assert gv == cv, f"{stale} ({key})"
            else:
                np.testing.assert_allclose(
                    np.array(gv, float),
                    np.array(cv, float),
                    rtol=OBS_RTOL,
                    atol=OBS_ATOL,
                    err_msg=f"{stale} ({key})",
                )


def test_fixtures_up_to_date():
    """Regenerated fixtures match the committed files (observation values within tolerance)."""
    tool = _load_fixture_tool()
    fixtures = tool.build_fixtures()
    path_text = (tool.FIXTURE_DIR / "path_processing.txt").read_text()
    assert fixtures["path_processing.txt"] == path_text, (
        "path_processing.txt is stale; run tools/make_parity_fixtures.py"
    )
    _assert_observation_close(
        fixtures["observation.txt"], (tool.FIXTURE_DIR / "observation.txt").read_text()
    )


def test_observation_compare_tolerates_drift_and_flags_shape_changes():
    """Tiny float drift passes; changed values, counts or integers fail as stale."""
    committed = "case a\npose 1.0 2.0 0.5\nlast_idx 3\ncostmap 0.05 -1.0 -1.0 2 1 0 254\n"
    _assert_observation_close(committed.replace("2.0", "2.0000000001"), committed)
    # MuJoCo 4 velocities differ by ~5e-6 between machines.
    _assert_observation_close(committed.replace("0.5", "0.500005"), committed)
    for changed in (
        committed.replace("2.0", "2.1"),
        committed.replace("pose 1.0 2.0 0.5", "pose 1.0 2.0"),
        committed.replace("last_idx 3", "last_idx 4"),
        committed.replace("0 254", "0 253"),
    ):
        with pytest.raises(AssertionError, match="stale"):
            _assert_observation_close(changed, committed)
