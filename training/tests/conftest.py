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
