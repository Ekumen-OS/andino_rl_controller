// Copyright 2026 Ekumen Inc.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>

namespace andino_rl_nav2_controller {

using Point2 = std::array<double, 2>;

inline constexpr std::size_t kStateDim = 24;
inline constexpr std::size_t kPatchSize = 16;
inline constexpr double kPatchFov = 2.4;
inline constexpr std::size_t kPatchDim = kPatchSize * kPatchSize;
inline constexpr std::size_t kObsDim = kStateDim + kPatchDim;
inline constexpr std::size_t kHistoryLen = 3;

inline constexpr double kPathSpacing = 0.025;
inline constexpr std::size_t kPathSmoothHalfWindow = 4;
inline constexpr std::size_t kPathTangentSpan = 5;

inline constexpr double kGoalZoneRadius = 1.0;
inline constexpr double kCteNorm = 1.0;
inline constexpr double kGoalDistNorm = 5.0;
inline constexpr double kNav2CostMax = 254.0;

inline constexpr double kPi = 3.14159265358979323846;

}  // namespace andino_rl_nav2_controller
