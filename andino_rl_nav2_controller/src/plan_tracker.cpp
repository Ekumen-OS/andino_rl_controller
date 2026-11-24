// Copyright 2026 Ekumen Inc.
// SPDX-License-Identifier: BSD-3-Clause

#include "andino_rl_nav2_controller/plan_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "andino_rl_nav2_controller/observation.hpp"

namespace andino_rl_nav2_controller {
namespace {

constexpr double kSameGoalXy = 0.10;
constexpr double kSameGoalYaw = 0.10;

double wrapAngle(double a) { return std::remainder(a, 2.0 * kPi); }

}  // namespace

void PlanTracker::reset() {
  path_.clear();
  goal_yaw_ = 0.0;
  progress_idx_ = 0;
  vel_hist_.fill(0.0F);
  act_hist_.fill(0.0F);
}

bool PlanTracker::onNewPlan(std::vector<Point2> processed, double goal_yaw,
                            std::optional<Point2> robot_xy) {
  if (processed.size() < 2) {
    if (processed.empty()) {
      return false;
    }
    const Point2 goal = processed.front();
    if (!path_.empty() && std::hypot(goal[0] - path_.back()[0], goal[1] - path_.back()[1]) <=
                              kSameGoalXy) {
      return false;
    }
    if (!robot_xy) {
      return false;
    }
    // A robot exactly on the goal gives a zero-length path; projection skips zero-length
    // segments and the tangent yaw falls back to 0, so the state stays finite.
    processed = {*robot_xy, goal};
  } else if (!path_.empty() && robot_xy) {
    const Point2& cur = path_.back();
    const Point2& next = processed.back();
    const bool in_zone =
        std::hypot(robot_xy->at(0) - cur[0], robot_xy->at(1) - cur[1]) <= kGoalZoneRadius;
    const bool same_goal = std::hypot(next[0] - cur[0], next[1] - cur[1]) <= kSameGoalXy &&
                           std::abs(wrapAngle(goal_yaw - goal_yaw_)) <= kSameGoalYaw;
    if (in_zone && same_goal) {
      return false;
    }
  }
  path_ = std::move(processed);
  goal_yaw_ = goal_yaw;
  progress_idx_ = 0;
  return true;
}

void PlanTracker::pushVelocity(float v_norm, float w_norm) {
  pushHistory(vel_hist_, {std::clamp(v_norm, -1.0F, 1.0F), std::clamp(w_norm, -1.0F, 1.0F)});
}

void PlanTracker::pushAction(float a_v, float a_w) {
  pushHistory(act_hist_, {std::clamp(a_v, -1.0F, 1.0F), std::clamp(a_w, -1.0F, 1.0F)});
}

void PlanTracker::advanceProgress(std::size_t idx) { progress_idx_ = std::max(progress_idx_, idx); }

}  // namespace andino_rl_nav2_controller
