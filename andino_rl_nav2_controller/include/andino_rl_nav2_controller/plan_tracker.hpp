// Copyright 2026 Ekumen Inc.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <vector>

#include "andino_rl_nav2_controller/constants.hpp"

namespace andino_rl_nav2_controller {

/// Plan, goal, progress ratchet and velocity/action histories of the controller. Not thread
/// safe; the owner serializes access.
class PlanTracker {
 public:
  /// Clears the path and zeroes both histories (end of a task).
  void reset();

  /// Takes an already transformed and processed path. Returns false when the plan is ignored:
  /// a replan to the same goal while the robot is inside the goal zone, or a plan with fewer than
  /// two points that has no usable fallback. A short plan keeps the previous one when its goal is
  /// within 0.10 m of the current goal, else becomes [robot_xy, goal]. Accepting a plan resets the
  /// ratchet and never touches the histories.
  bool onNewPlan(std::vector<Point2> processed, double goal_yaw, std::optional<Point2> robot_xy);

  /// Both clip to [-1, 1] and insert as the newest entry.
  void pushVelocity(float v_norm, float w_norm);
  void pushAction(float a_v, float a_w);

  /// Raises the ratchet; it never decreases within a plan.
  void advanceProgress(std::size_t idx);

  bool hasPath() const { return !path_.empty(); }
  const std::vector<Point2>& path() const { return path_; }
  double goalYaw() const { return goal_yaw_; }
  std::size_t progressIdx() const { return progress_idx_; }
  const std::array<float, 2 * kHistoryLen>& velHist() const { return vel_hist_; }
  const std::array<float, 2 * kHistoryLen>& actHist() const { return act_hist_; }

 private:
  std::vector<Point2> path_;
  double goal_yaw_{0.0};
  std::size_t progress_idx_{0};
  std::array<float, 2 * kHistoryLen> vel_hist_{};
  std::array<float, 2 * kHistoryLen> act_hist_{};
};

}  // namespace andino_rl_nav2_controller
