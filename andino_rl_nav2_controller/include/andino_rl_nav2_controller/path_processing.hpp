// Copyright 2026 Ekumen Inc.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <vector>

#include "andino_rl_nav2_controller/constants.hpp"

namespace andino_rl_nav2_controller {

/// Resamples `raw` to `kPathSpacing` arc-length spacing and applies a centered moving average
/// (half-window `kPathSmoothHalfWindow`, shrinking at the ends). Endpoints are kept exactly.
/// Mirrors `process_path` in training/andino_rl/envs/path_processing.py.
std::vector<Point2> processPath(const std::vector<Point2>& raw);

/// Heading of the chord from `idx` to `kPathTangentSpan` points ahead, clamped to the path.
/// Returns 0 for an empty path.
double pathTangentYaw(const std::vector<Point2>& path, std::size_t idx);

}  // namespace andino_rl_nav2_controller
