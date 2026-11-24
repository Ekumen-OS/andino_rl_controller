// Copyright 2026 Ekumen Inc.
// SPDX-License-Identifier: BSD-3-Clause

#include "andino_rl_nav2_controller/observation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include "andino_rl_nav2_controller/path_processing.hpp"

namespace andino_rl_nav2_controller {
namespace {

constexpr std::size_t kNumLookaheads = 3;

double norm(double dx, double dy) { return std::sqrt(dx * dx + dy * dy); }

// Body-frame sample offsets, as float32 like the training env's np.linspace(..., dtype=float32).
std::array<float, kPatchSize> patchOffsets() {
  const double start = -kPatchFov / 2.0;
  const double stop = kPatchFov / 2.0;
  const double step = (stop - start) / static_cast<double>(kPatchSize - 1);
  std::array<float, kPatchSize> out{};
  for (std::size_t i = 0; i + 1 < kPatchSize; ++i) {
    out[i] = static_cast<float>(static_cast<double>(i) * step + start);
  }
  out[kPatchSize - 1] = static_cast<float>(stop);
  return out;
}

}  // namespace

Projection projectOnPath(const std::vector<Point2>& path, double x, double y) {
  std::size_t idx_grid = 0;
  double grid_d = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < path.size(); ++i) {
    const double d = norm(path[i][0] - x, path[i][1] - y);
    if (d < grid_d) {
      grid_d = d;
      idx_grid = i;
    }
  }
  Projection best{grid_d, idx_grid, 0.0};

  double best_d = std::numeric_limits<double>::infinity();
  const auto check_segment = [&](std::size_t seg) {
    const Point2& a = path[seg];
    const Point2& b = path[seg + 1];
    const double abx = b[0] - a[0];
    const double aby = b[1] - a[1];
    const double ab_norm_sq = abx * abx + aby * aby;
    if (ab_norm_sq < 1e-12) {
      return;
    }
    const double t = std::clamp(((x - a[0]) * abx + (y - a[1]) * aby) / ab_norm_sq, 0.0, 1.0);
    const double d = norm(x - (a[0] + t * abx), y - (a[1] + t * aby));
    if (d < best_d) {
      best_d = d;
      const double cross = abx * (y - a[1]) - aby * (x - a[0]);
      best = {cross >= 0.0 ? d : -d, seg, t};
    }
  };
  if (idx_grid > 0) {
    check_segment(idx_grid - 1);
  }
  if (idx_grid + 1 < path.size()) {
    check_segment(idx_grid);
  }
  return best;
}

std::array<float, kStateDim> buildState(const StateInput& in) {
  if (in.lookaheads.size() != kNumLookaheads) {
    throw std::invalid_argument("buildState: expected 3 lookahead distances");
  }
  if (in.path.empty()) {
    throw std::invalid_argument("buildState: empty path");
  }
  const auto& path = in.path;
  const double c = std::cos(in.yaw);
  const double s = std::sin(in.yaw);
  const Projection proj = projectOnPath(path, in.x, in.y);

  std::array<float, kStateDim> state{};
  std::size_t n = 0;
  for (const float v : in.vel_hist) {
    state[n++] = v;
  }

  const std::size_t start = std::max(in.progress_idx, proj.seg_idx);
  for (const double target : in.lookaheads) {
    if (start >= path.size()) {
      state[n++] = 0.0F;
      state[n++] = 0.0F;
      continue;
    }
    std::size_t pick = path.size() - 1;
    for (std::size_t i = start; i < path.size(); ++i) {
      if (norm(path[i][0] - in.x, path[i][1] - in.y) >= target) {
        pick = i;
        break;
      }
    }
    const double dx = path[pick][0] - in.x;
    const double dy = path[pick][1] - in.y;
    state[n++] = static_cast<float>((c * dx + s * dy) / in.waypoint_norm);
    state[n++] = static_cast<float>((-s * dx + c * dy) / in.waypoint_norm);
  }

  const double path_yaw = pathTangentYaw(path, proj.seg_idx);
  state[n++] = static_cast<float>(
      std::atan2(std::sin(path_yaw - in.yaw), std::cos(path_yaw - in.yaw)) / kPi);
  state[n++] = static_cast<float>(std::clamp(proj.cte_signed / kCteNorm, -1.0, 1.0));

  const double dist_goal = norm(in.x - path.back()[0], in.y - path.back()[1]);
  state[n++] = static_cast<float>(std::clamp(dist_goal / kGoalDistNorm, 0.0, 1.0));
  state[n++] = static_cast<float>(std::clamp(dist_goal / kGoalZoneRadius, 0.0, 1.0));

  const double goal_yaw_err = in.goal_yaw - in.yaw;
  state[n++] = static_cast<float>(std::sin(goal_yaw_err));
  state[n++] = static_cast<float>(std::cos(goal_yaw_err));

  for (const float a : in.act_hist) {
    state[n++] = a;
  }
  return state;
}

std::array<float, kPatchDim> samplePatch(const CostLookup& lookup, double x, double y, double yaw) {
  static const std::array<float, kPatchSize> offsets = patchOffsets();
  const double c = std::cos(yaw);
  const double s = std::sin(yaw);
  std::array<float, kPatchDim> patch{};
  for (std::size_t i = 0; i < kPatchSize; ++i) {
    const auto bx = static_cast<double>(offsets[i]);
    for (std::size_t j = 0; j < kPatchSize; ++j) {
      const auto by = static_cast<double>(offsets[j]);
      patch[i * kPatchSize + j] = lookup(x + c * bx - s * by, y + s * bx + c * by);
    }
  }
  return patch;
}

float normalizeCost(unsigned char cost) {
  return std::min(1.0F, static_cast<float>(cost) / static_cast<float>(kNav2CostMax));
}

std::array<float, 2> normalizeVelocity(double linear, double angular, double max_linear_vel,
                                       double max_angular_vel) {
  return {static_cast<float>(std::clamp(linear / max_linear_vel, -1.0, 1.0)),
          static_cast<float>(std::clamp(angular / max_angular_vel, -1.0, 1.0))};
}

void pushHistory(std::array<float, 2 * kHistoryLen>& history, const std::array<float, 2>& newest) {
  std::copy_backward(history.begin(), history.end() - 2, history.end());
  history[0] = newest[0];
  history[1] = newest[1];
}

}  // namespace andino_rl_nav2_controller
