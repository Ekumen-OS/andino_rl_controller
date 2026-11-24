// Copyright 2026 Ekumen Inc.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "andino_rl_nav2_controller/observation.hpp"
#include "nav2_costmap_2d/costmap_2d.hpp"

namespace andino_rl_nav2_controller {

/// Normalized cost lookup over `costmap` (1.0 outside it). The lookup keeps a reference to
/// `costmap`; the caller holds the costmap mutex while using it.
CostLookup costmapLookup(const nav2_costmap_2d::Costmap2D& costmap);

}  // namespace andino_rl_nav2_controller
