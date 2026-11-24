// Copyright 2026 Ekumen Inc.
// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>

#include <optional>
#include <vector>

#include "andino_rl_nav2_controller/plan_tracker.hpp"

using andino_rl_nav2_controller::PlanTracker;
using andino_rl_nav2_controller::Point2;

namespace {

std::vector<Point2> lineTo(double gx) {
  std::vector<Point2> p;
  for (double x = 0.0; x <= gx + 1e-9; x += 0.5) {
    p.push_back({x, 0.0});
  }
  return p;
}

}  // namespace

TEST(PlanTracker, ReplanInGoalZoneIgnored) {
  PlanTracker t;
  ASSERT_TRUE(t.onNewPlan(lineTo(5.0), 0.3, Point2{0.0, 0.0}));
  t.advanceProgress(7);
  const auto before = t.path();
  EXPECT_FALSE(t.onNewPlan(lineTo(5.0), 0.3, Point2{4.5, 0.0}));
  EXPECT_EQ(t.path(), before);
  EXPECT_EQ(t.progressIdx(), 7U);
}

TEST(PlanTracker, NewGoalInGoalZoneAccepted) {
  PlanTracker t;
  ASSERT_TRUE(t.onNewPlan(lineTo(5.0), 0.3, Point2{0.0, 0.0}));
  t.advanceProgress(7);
  EXPECT_TRUE(t.onNewPlan(lineTo(4.5), 0.3, Point2{4.5, 0.0}));
  EXPECT_EQ(t.path().back(), (Point2{4.5, 0.0}));
  EXPECT_EQ(t.progressIdx(), 0U);
}

TEST(PlanTracker, NewGoalYawInGoalZoneAccepted) {
  PlanTracker t;
  ASSERT_TRUE(t.onNewPlan(lineTo(5.0), 0.3, Point2{0.0, 0.0}));
  EXPECT_TRUE(t.onNewPlan(lineTo(5.0), 1.3, Point2{4.5, 0.0}));
  EXPECT_DOUBLE_EQ(t.goalYaw(), 1.3);
}

TEST(PlanTracker, ReplanOutsideGoalZoneAccepted) {
  PlanTracker t;
  ASSERT_TRUE(t.onNewPlan(lineTo(5.0), 0.3, Point2{0.0, 0.0}));
  t.pushVelocity(0.5F, -0.5F);
  t.pushAction(0.4F, 0.2F);
  t.advanceProgress(7);
  EXPECT_TRUE(t.onNewPlan(lineTo(5.0), 0.3, Point2{3.0, 0.0}));
  EXPECT_FLOAT_EQ(t.actHist()[0], 0.4F);
  EXPECT_FLOAT_EQ(t.actHist()[1], 0.2F);
  EXPECT_EQ(t.progressIdx(), 0U);
  EXPECT_FLOAT_EQ(t.velHist()[0], 0.5F);
  EXPECT_FLOAT_EQ(t.velHist()[1], -0.5F);
}

TEST(PlanTracker, SinglePosePlanKeepsPrevious) {
  PlanTracker t;
  ASSERT_TRUE(t.onNewPlan(lineTo(5.0), 0.3, Point2{0.0, 0.0}));
  const auto before = t.path();
  EXPECT_FALSE(t.onNewPlan({{5.0, 0.0}}, 1.0, Point2{4.9, 0.0}));
  EXPECT_EQ(t.path(), before);
  EXPECT_DOUBLE_EQ(t.goalYaw(), 0.3);
}

TEST(PlanTracker, SinglePosePlanWithoutPrevious) {
  PlanTracker t;
  EXPECT_TRUE(t.onNewPlan({{5.0, 0.0}}, 1.0, Point2{4.9, 0.0}));
  EXPECT_EQ(t.path(), (std::vector<Point2>{{4.9, 0.0}, {5.0, 0.0}}));
  EXPECT_DOUBLE_EQ(t.goalYaw(), 1.0);
}

TEST(PlanTracker, SinglePosePlanWithoutPreviousOrRobotIgnored) {
  PlanTracker t;
  EXPECT_FALSE(t.onNewPlan({{5.0, 0.0}}, 1.0, std::nullopt));
  EXPECT_FALSE(t.hasPath());
}

TEST(PlanTracker, SinglePosePlanToNewGoalReplacesPrevious) {
  PlanTracker t;
  ASSERT_TRUE(t.onNewPlan(lineTo(5.0), 0.3, Point2{0.0, 0.0}));
  EXPECT_TRUE(t.onNewPlan({{1.0, 0.0}}, 1.0, Point2{0.5, 0.0}));
  EXPECT_EQ(t.path(), (std::vector<Point2>{{0.5, 0.0}, {1.0, 0.0}}));
  EXPECT_DOUBLE_EQ(t.goalYaw(), 1.0);
}

TEST(PlanTracker, GoalYawComparisonWraps) {
  PlanTracker t;
  ASSERT_TRUE(t.onNewPlan(lineTo(5.0), 3.1, Point2{0.0, 0.0}));
  EXPECT_FALSE(t.onNewPlan(lineTo(5.0), -3.1, Point2{4.5, 0.0}));
  EXPECT_DOUBLE_EQ(t.goalYaw(), 3.1);
}

TEST(PlanTracker, ResetZeroesHistories) {
  PlanTracker t;
  ASSERT_TRUE(t.onNewPlan(lineTo(5.0), 0.3, Point2{0.0, 0.0}));
  for (int i = 0; i < 3; ++i) {
    t.pushVelocity(0.5F, 0.5F);
    t.pushAction(0.4F, -0.4F);
  }
  t.reset();
  EXPECT_FALSE(t.hasPath());
  for (float v : t.velHist()) EXPECT_EQ(v, 0.0F);
  for (float a : t.actHist()) EXPECT_EQ(a, 0.0F);
}

TEST(PlanTracker, PreemptKeepsHistory) {
  PlanTracker t;
  ASSERT_TRUE(t.onNewPlan(lineTo(5.0), 0.3, Point2{0.0, 0.0}));
  t.pushVelocity(0.5F, 0.25F);
  t.pushAction(0.4F, -0.4F);
  t.advanceProgress(9);
  const auto vel = t.velHist();
  const auto act = t.actHist();
  EXPECT_TRUE(t.onNewPlan({{1.0, 0.0}, {0.0, 1.0}, {-3.0, 2.0}}, 2.0, Point2{1.0, 0.0}));
  EXPECT_EQ(t.velHist(), vel);
  EXPECT_EQ(t.actHist(), act);
  EXPECT_EQ(t.progressIdx(), 0U);
  EXPECT_DOUBLE_EQ(t.goalYaw(), 2.0);
}

TEST(PlanTracker, PushesClipAndShiftNewestFirst) {
  PlanTracker t;
  t.pushVelocity(2.0F, -3.0F);
  t.pushVelocity(0.1F, 0.2F);
  EXPECT_FLOAT_EQ(t.velHist()[0], 0.1F);
  EXPECT_FLOAT_EQ(t.velHist()[2], 1.0F);
  EXPECT_FLOAT_EQ(t.velHist()[3], -1.0F);
}
