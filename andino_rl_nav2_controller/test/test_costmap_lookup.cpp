// Copyright 2026 Ekumen Inc.
// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>

#include "andino_rl_nav2_controller/costmap_lookup.hpp"
#include "andino_rl_nav2_controller/observation.hpp"
#include "nav2_costmap_2d/cost_values.hpp"
#include "nav2_costmap_2d/costmap_2d.hpp"

namespace andino_rl_nav2_controller {
namespace {

// 10 x 8 cells of 0.1 m with the lower-left corner at (1.0, -2.0).
constexpr double kRes = 0.1;
constexpr double kOx = 1.0;
constexpr double kOy = -2.0;

nav2_costmap_2d::Costmap2D makeCostmap() { return {10, 8, kRes, kOx, kOy, 0}; }

TEST(CostmapLookup, InsideReturnsNormalizedCost) {
  auto costmap = makeCostmap();
  costmap.setCost(3, 2, 127);
  const auto lookup = costmapLookup(costmap);
  EXPECT_EQ(lookup(kOx + 3.5 * kRes, kOy + 2.5 * kRes), 127.0F / 254.0F);
  EXPECT_EQ(lookup(kOx + 0.5 * kRes, kOy + 0.5 * kRes), 0.0F);
}

TEST(CostmapLookup, NoInformationIsOne) {
  auto costmap = makeCostmap();
  costmap.setCost(4, 5, nav2_costmap_2d::NO_INFORMATION);
  EXPECT_EQ(costmapLookup(costmap)(kOx + 4.5 * kRes, kOy + 5.5 * kRes), 1.0F);
}

TEST(CostmapLookup, OutsideEveryEdgeIsOne) {
  const auto costmap = makeCostmap();
  const auto lookup = costmapLookup(costmap);
  const double mid_x = kOx + 5.5 * kRes;
  const double mid_y = kOy + 4.5 * kRes;
  EXPECT_EQ(lookup(kOx - 0.5 * kRes, mid_y), 1.0F);   // below origin x
  EXPECT_EQ(lookup(mid_x, kOy - 0.5 * kRes), 1.0F);   // below origin y
  EXPECT_EQ(lookup(kOx + 10.5 * kRes, mid_y), 1.0F);  // beyond +x edge
  EXPECT_EQ(lookup(mid_x, kOy + 8.5 * kRes), 1.0F);   // beyond +y edge
}

TEST(CostmapLookup, PatchNearTheEdgeNeverExceedsOne) {
  auto costmap = makeCostmap();
  costmap.setCost(0, 0, nav2_costmap_2d::NO_INFORMATION);
  costmap.setCost(1, 0, nav2_costmap_2d::LETHAL_OBSTACLE);
  // Robot at the lower-left corner: most samples fall outside the map.
  const auto patch = samplePatch(costmapLookup(costmap), kOx + 0.05, kOy + 0.05, 0.0);
  int outside = 0;
  int free = 0;
  for (const float v : patch) {
    EXPECT_GE(v, 0.0F);
    EXPECT_LE(v, 1.0F);
    outside += v == 1.0F ? 1 : 0;
    free += v == 0.0F ? 1 : 0;
  }
  EXPECT_GT(outside, 0);
  EXPECT_GT(free, 0);
}

}  // namespace
}  // namespace andino_rl_nav2_controller
