// Copyright 2026 Ekumen Inc.
// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "andino_rl_nav2_controller/path_processing.hpp"
#include "fixtures.hpp"

namespace andino_rl_nav2_controller {
namespace {

constexpr double kTol = 1e-9;

std::vector<Point2> toPoints(const std::vector<double>& flat) {
  std::vector<Point2> out;
  for (std::size_t i = 0; i + 1 < flat.size(); i += 2) {
    out.push_back({flat[i], flat[i + 1]});
  }
  return out;
}

TEST(PathProcessing, MatchesTrainingFixture) {
  const auto cases = test::loadFixture("path_processing.txt");
  ASSERT_EQ(cases.size(), 7u);
  double max_path_err = 0.0;
  double max_yaw_err = 0.0;
  for (const auto& c : cases) {
    SCOPED_TRACE(c.name);
    const auto expected = toPoints(c.get("out"));
    const auto out = processPath(toPoints(c.get("raw")));
    ASSERT_EQ(out.size(), expected.size());
    for (std::size_t i = 0; i < out.size(); ++i) {
      for (std::size_t k = 0; k < 2; ++k) {
        const double err = std::abs(out[i][k] - expected[i][k]);
        max_path_err = std::max(max_path_err, err);
        EXPECT_LE(err, kTol) << "point " << i << " coord " << k;
      }
    }
    const auto tangents = c.getAll("tangent");
    ASSERT_FALSE(tangents.empty());
    for (const auto& t : tangents) {
      const auto idx = static_cast<std::size_t>(t[0]);
      const double err = std::abs(pathTangentYaw(expected, idx) - t[1]);
      max_yaw_err = std::max(max_yaw_err, err);
      EXPECT_LE(err, kTol) << "tangent idx " << idx;
    }
  }
  RecordProperty("max_path_err", test::scientific(max_path_err));
  RecordProperty("max_tangent_err", test::scientific(max_yaw_err));
}

TEST(PathProcessing, EmptyPath) {
  EXPECT_TRUE(processPath({}).empty());
  EXPECT_EQ(pathTangentYaw({}, 0), 0.0);
}

}  // namespace
}  // namespace andino_rl_nav2_controller
