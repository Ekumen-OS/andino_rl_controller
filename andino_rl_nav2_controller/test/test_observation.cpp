// Copyright 2026 Ekumen Inc.
// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "andino_rl_nav2_controller/observation.hpp"
#include "fixtures.hpp"

namespace andino_rl_nav2_controller {
namespace {

constexpr double kStateTol = 1e-5;

std::array<float, 2 * kHistoryLen> toHistory(const std::vector<double>& values) {
  std::array<float, 2 * kHistoryLen> out{};
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = static_cast<float>(values.at(i));
  }
  return out;
}

// Normalized-cost lookup over the fixture costmap crop: costmap <res> <ox> <oy> <w> <h> <costs>.
CostLookup fixtureLookup(const std::vector<double>& costmap) {
  const double res = costmap.at(0);
  const double ox = costmap.at(1);
  const double oy = costmap.at(2);
  const auto w = static_cast<long>(costmap.at(3));
  const auto h = static_cast<long>(costmap.at(4));
  std::vector<unsigned char> cells;
  for (std::size_t i = 5; i < costmap.size(); ++i) {
    cells.push_back(static_cast<unsigned char>(costmap[i]));
  }
  EXPECT_EQ(cells.size(), static_cast<std::size_t>(w * h));
  return [=](double wx, double wy) {
    const auto col = static_cast<long>(std::floor((wx - ox) / res));
    const auto row = static_cast<long>(std::floor((wy - oy) / res));
    if (col < 0 || row < 0 || col >= w || row >= h) {
      return 1.0F;
    }
    return normalizeCost(cells[static_cast<std::size_t>(row * w + col)]);
  };
}

TEST(Observation, MatchesTrainingFixture) {
  const auto cases = test::loadFixture("observation.txt");
  ASSERT_EQ(cases.size(), 5u);
  double max_state_err = 0.0;
  for (const auto& c : cases) {
    SCOPED_TRACE(c.name);
    const auto& path_flat = c.get("path");
    const auto& pose = c.get("pose");
    StateInput in;
    for (std::size_t i = 0; i + 1 < path_flat.size(); i += 2) {
      in.path.push_back({path_flat[i], path_flat[i + 1]});
    }
    in.x = pose.at(0);
    in.y = pose.at(1);
    in.yaw = pose.at(2);
    in.goal_yaw = c.get("goal_yaw").at(0);
    in.progress_idx = static_cast<std::size_t>(c.get("last_idx").at(0));
    in.vel_hist = toHistory(c.get("vel_hist"));
    in.act_hist = toHistory(c.get("act_hist"));
    in.lookaheads = {0.2, 0.4, 0.8};
    in.waypoint_norm = 10.0;

    const auto state = buildState(in);
    const auto& expected_state = c.get("state");
    ASSERT_EQ(expected_state.size(), kStateDim);
    for (std::size_t i = 0; i < kStateDim; ++i) {
      const double err = std::abs(static_cast<double>(state[i]) - expected_state[i]);
      max_state_err = std::max(max_state_err, err);
      EXPECT_LE(err, kStateTol) << "state[" << i << "]";
    }

    const auto patch = samplePatch(fixtureLookup(c.get("costmap")), in.x, in.y, in.yaw);
    const auto& expected_patch = c.get("patch");
    ASSERT_EQ(expected_patch.size(), kPatchDim);
    for (std::size_t i = 0; i < kPatchDim; ++i) {
      EXPECT_EQ(patch[i], static_cast<float>(expected_patch[i])) << "patch[" << i << "]";
    }
  }
  RecordProperty("max_state_err", test::scientific(max_state_err));
}

TEST(Observation, NoInformationIsOne) { EXPECT_FLOAT_EQ(normalizeCost(255), 1.0f); }

TEST(Observation, CostIsNormalizedByLethal) {
  EXPECT_EQ(normalizeCost(0), 0.0F);
  EXPECT_EQ(normalizeCost(254), 1.0F);
  EXPECT_EQ(normalizeCost(127), 127.0F / 254.0F);
}

TEST(Observation, PatchOutsideMapIsOne) {
  const CostLookup outside = [](double, double) { return 1.0F; };
  for (const float v : samplePatch(outside, 0.0, 0.0, 0.3)) {
    EXPECT_EQ(v, 1.0F);
  }
}

TEST(Observation, PatchRowsAreForwardColumnsAreLeft) {
  // Robot at the origin facing +y: forward is +y, left is -x.
  const CostLookup ahead = [](double, double wy) { return wy > 0.0 ? 1.0F : 0.0F; };
  const CostLookup left = [](double wx, double) { return wx < 0.0 ? 1.0F : 0.0F; };
  const std::size_t last = kPatchSize - 1;
  const auto patch_ahead = samplePatch(ahead, 0.0, 0.0, kPi / 2.0);
  EXPECT_EQ(patch_ahead[last * kPatchSize], 1.0F);
  EXPECT_EQ(patch_ahead[last], 0.0F);
  const auto patch_left = samplePatch(left, 0.0, 0.0, kPi / 2.0);
  EXPECT_EQ(patch_left[last], 1.0F);
  EXPECT_EQ(patch_left[last * kPatchSize], 0.0F);
}

TEST(Observation, VelocityIsClippedToUnit) {
  const auto fast = normalizeVelocity(0.5, -3.0, 0.2, 1.0);
  EXPECT_EQ(fast[0], 1.0F);
  EXPECT_EQ(fast[1], -1.0F);
  const auto slow = normalizeVelocity(0.1, 0.25, 0.2, 1.0);
  EXPECT_FLOAT_EQ(slow[0], 0.5F);
  EXPECT_FLOAT_EQ(slow[1], 0.25F);
}

TEST(Observation, HistoryIsNewestFirst) {
  std::array<float, 2 * kHistoryLen> hist{};
  pushHistory(hist, {0.1F, 0.2F});
  pushHistory(hist, {0.3F, 0.4F});
  const std::array<float, 2 * kHistoryLen> expected{0.3F, 0.4F, 0.1F, 0.2F, 0.0F, 0.0F};
  EXPECT_EQ(hist, expected);
  pushHistory(hist, {0.5F, 0.6F});
  pushHistory(hist, {0.7F, 0.8F});
  const std::array<float, 2 * kHistoryLen> dropped{0.7F, 0.8F, 0.5F, 0.6F, 0.3F, 0.4F};
  EXPECT_EQ(hist, dropped);
}

TEST(Observation, BuildStateRejectsWrongLookaheadCount) {
  StateInput in{};
  in.path = {{0.0, 0.0}, {1.0, 0.0}};
  in.lookaheads = {0.2, 0.4};
  in.waypoint_norm = 10.0;
  EXPECT_THROW(buildState(in), std::invalid_argument);
}

TEST(Observation, BuildStateRejectsEmptyPath) {
  StateInput in{};
  in.lookaheads = {0.2, 0.4, 0.8};
  in.waypoint_norm = 10.0;
  EXPECT_THROW(buildState(in), std::invalid_argument);
}

}  // namespace
}  // namespace andino_rl_nav2_controller
