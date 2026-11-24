# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Nav2 InflationLayer cost values, shared by the training grid and the deployed costmaps."""

import numpy as np

RESOLUTION = 0.05
INSCRIBED_RADIUS = 0.12
INFLATION_RADIUS = 0.5
COST_SCALING = 4.0
LETHAL = 254
INSCRIBED = 253

_EPS = 1e-9


def nav2_inflation_cost(dist_m: np.ndarray) -> np.ndarray:
    """Nav2 cost (uint8) at ``dist_m`` metres from the nearest lethal cell."""
    d = np.asarray(dist_m, dtype=np.float64)
    decay = np.floor((INSCRIBED - 1) * np.exp(-COST_SCALING * (d - INSCRIBED_RADIUS)))
    cost = np.where(d <= INFLATION_RADIUS + _EPS, decay, 0.0)
    cost = np.where(d <= INSCRIBED_RADIUS + _EPS, INSCRIBED, cost)
    cost = np.where(d <= _EPS, LETHAL, cost)
    return cost.astype(np.uint8)
