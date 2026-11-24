// Copyright 2026 Ekumen Inc.
// SPDX-License-Identifier: BSD-3-Clause

#include "andino_rl_nav2_controller/costmap_lookup.hpp"

namespace andino_rl_nav2_controller {

CostLookup costmapLookup(const nav2_costmap_2d::Costmap2D& costmap) {
  return [&costmap](double wx, double wy) {
    unsigned int mx = 0;
    unsigned int my = 0;
    if (!costmap.worldToMap(wx, wy, mx, my)) {
      return 1.0F;
    }
    return normalizeCost(costmap.getCost(mx, my));
  };
}

}  // namespace andino_rl_nav2_controller
