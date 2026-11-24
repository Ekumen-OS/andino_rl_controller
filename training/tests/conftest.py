# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared pytest fixtures."""

import pytest

from andino_rl.envs import AndinoEnv


@pytest.fixture
def env():
    """Yield a default AndinoEnv and close it after the test."""
    e = AndinoEnv()
    yield e
    e.close()


@pytest.fixture
def randomized_env():
    """Yield a domain-randomized AndinoEnv and close it after the test."""
    e = AndinoEnv(randomize=True)
    yield e
    e.close()


@pytest.fixture
def replan_env():
    """Yield an AndinoEnv with periodic replanning on, 0.3/0.3 goal tolerances, reset at seed 0."""
    e = AndinoEnv(replan=True)
    e.set_goal_tolerances(0.3, 0.3)
    e.reset(seed=0)
    yield e
    e.close()
