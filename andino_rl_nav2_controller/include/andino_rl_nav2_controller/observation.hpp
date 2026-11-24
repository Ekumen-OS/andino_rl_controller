// Copyright 2026 Ekumen Inc.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <vector>

#include "andino_rl_nav2_controller/constants.hpp"

namespace andino_rl_nav2_controller {

/// Chassis projection onto the path: signed cross-track error (left positive), segment start
/// index and position along that segment in [0, 1].
struct Projection {
  double cte_signed;
  std::size_t seg_idx;
  double t;
};

/// Requires a non-empty path.
Projection projectOnPath(const std::vector<Point2>& path, double x, double y);

struct StateInput {
  std::vector<Point2> path;
  double x, y, yaw, goal_yaw;
  /// Progress ratchet; lookaheads search path[max(progress_idx, seg_idx):].
  std::size_t progress_idx;
  /// Newest first: [v_t, w_t, v_t-1, w_t-1, v_t-2, w_t-2], normalized to [-1, 1].
  std::array<float, 2 * kHistoryLen> vel_hist;
  /// Newest first: [a_t-1 (v, w), a_t-2, a_t-3].
  std::array<float, 2 * kHistoryLen> act_hist;
  std::vector<double> lookaheads;
  double waypoint_norm;
};

/// 24-D state: [vel_hist(6) | waypoints(6) | path_yaw/pi | cte | dist/5 | dist/1 |
/// sin, cos goal yaw err | act_hist(6)]. Throws std::invalid_argument unless the path is
/// non-empty and there are 3 lookaheads.
std::array<float, kStateDim> buildState(const StateInput& in);

/// Normalized cost at a world point; 1.0 when outside the map.
using CostLookup = std::function<float(double wx, double wy)>;

/// Body-frame patch, row-major: row i = forward offset, column j = left offset, both over
/// linspace(-kPatchFov / 2, kPatchFov / 2, kPatchSize).
std::array<float, kPatchDim> samplePatch(const CostLookup& lookup, double x, double y, double yaw);

/// min(1, cost / 254); NO_INFORMATION (255) maps to 1.
float normalizeCost(unsigned char cost);

/// Measured velocity normalized by the bounds and clipped to [-1, 1].
std::array<float, 2> normalizeVelocity(double linear, double angular, double max_linear_vel,
                                       double max_angular_vel);

/// Inserts `newest` at the front of a newest-first history, dropping the oldest pair.
void pushHistory(std::array<float, 2 * kHistoryLen>& history, const std::array<float, 2>& newest);

}  // namespace andino_rl_nav2_controller
