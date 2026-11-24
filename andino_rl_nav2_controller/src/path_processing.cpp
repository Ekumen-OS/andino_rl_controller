// Copyright 2026 Ekumen Inc.
// SPDX-License-Identifier: BSD-3-Clause

#include "andino_rl_nav2_controller/path_processing.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace andino_rl_nav2_controller {
namespace {

constexpr double kDuplicateEps = 1e-9;
// Keeps a near-integer length / spacing from adding a sliver last segment.
constexpr double kCountEps = 1e-9;

std::vector<Point2> dropDuplicates(const std::vector<Point2>& raw) {
  std::vector<Point2> out{raw.front()};
  for (std::size_t i = 1; i < raw.size(); ++i) {
    const Point2& last = out.back();
    if (std::hypot(raw[i][0] - last[0], raw[i][1] - last[1]) >= kDuplicateEps) {
      out.push_back(raw[i]);
    }
  }
  return out;
}

std::vector<Point2> resample(const std::vector<Point2>& pts) {
  const std::size_t n_seg_in = pts.size() - 1;
  std::vector<double> seg(n_seg_in);
  std::vector<double> cum(pts.size(), 0.0);
  for (std::size_t i = 0; i < n_seg_in; ++i) {
    seg[i] = std::hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]);
    cum[i + 1] = cum[i] + seg[i];
  }
  const auto n_out = static_cast<std::size_t>(std::ceil(cum.back() / kPathSpacing - kCountEps));
  std::vector<Point2> out;
  out.reserve(n_out + 1);
  std::size_t i = 0;
  for (std::size_t k = 0; k < n_out; ++k) {
    const double s = static_cast<double>(k) * kPathSpacing;
    // Last segment whose start lies at or before s.
    while (i + 1 < n_seg_in && cum[i + 1] <= s) {
      ++i;
    }
    const double t = (s - cum[i]) / seg[i];
    out.push_back(
        {pts[i][0] + t * (pts[i + 1][0] - pts[i][0]), pts[i][1] + t * (pts[i + 1][1] - pts[i][1])});
  }
  out.push_back(pts.back());
  return out;
}

std::vector<Point2> smooth(const std::vector<Point2>& pts) {
  const std::size_t m = pts.size();
  std::vector<Point2> out(m);
  for (std::size_t i = 0; i < m; ++i) {
    const std::size_t k = std::min({i, m - 1 - i, kPathSmoothHalfWindow});
    Point2 acc{0.0, 0.0};
    for (std::size_t j = i - k; j <= i + k; ++j) {
      acc[0] += pts[j][0];
      acc[1] += pts[j][1];
    }
    const auto n = static_cast<double>(2 * k + 1);
    out[i] = {acc[0] / n, acc[1] / n};
  }
  return out;
}

}  // namespace

std::vector<Point2> processPath(const std::vector<Point2>& raw) {
  if (raw.empty()) {
    return {};
  }
  const auto pts = dropDuplicates(raw);
  if (pts.size() == 1) {
    return pts;
  }
  return smooth(resample(pts));
}

double pathTangentYaw(const std::vector<Point2>& path, std::size_t idx) {
  if (path.empty()) {
    return 0.0;
  }
  const auto last = static_cast<std::ptrdiff_t>(path.size()) - 1;
  const auto span = static_cast<std::ptrdiff_t>(kPathTangentSpan);
  const auto a =
      std::max<std::ptrdiff_t>(0, std::min(static_cast<std::ptrdiff_t>(idx), last - span));
  const auto b = std::min(a + span, last);
  const auto& pa = path[static_cast<std::size_t>(a)];
  const auto& pb = path[static_cast<std::size_t>(b)];
  return std::atan2(pb[1] - pa[1], pb[0] - pa[0]);
}

}  // namespace andino_rl_nav2_controller
