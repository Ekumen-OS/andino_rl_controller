# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Path post-processing shared with the Nav2 controller plugin (resample + moving average).

The C++ plugin implements the same steps and is tested against fixtures generated from this
module (``tools/make_parity_fixtures.py``), so change both sides together.
"""

import math

import numpy as np

PATH_SPACING = 0.025
PATH_SMOOTH_HALF_WINDOW = 4
PATH_TANGENT_SPAN = 5

_DUPLICATE_EPS = 1e-9
# Keeps a near-integer length / spacing from adding a sliver last segment.
_COUNT_EPS = 1e-9


def _drop_duplicates(raw: np.ndarray) -> np.ndarray:
    keep = [0]
    for i in range(1, len(raw)):
        d = raw[i] - raw[keep[-1]]
        if math.hypot(d[0], d[1]) >= _DUPLICATE_EPS:
            keep.append(i)
    return raw[keep]


def _resample(pts: np.ndarray) -> np.ndarray:
    """Points every ``PATH_SPACING`` m of arc length, plus the exact end point."""
    d = np.diff(pts, axis=0)
    seg = np.hypot(d[:, 0], d[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    n_seg = math.ceil(cum[-1] / PATH_SPACING - _COUNT_EPS)
    s = np.arange(n_seg) * PATH_SPACING
    i = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    t = (s - cum[i]) / seg[i]
    out = pts[i] + t[:, None] * d[i]
    return np.vstack([out, pts[-1]])


def _smooth(pts: np.ndarray) -> np.ndarray:
    """Centered moving average; the half-window shrinks to stay symmetric near the ends."""
    m = len(pts)
    idx = np.arange(m)
    k = np.minimum(np.minimum(idx, m - 1 - idx), PATH_SMOOTH_HALF_WINDOW)
    acc = np.zeros_like(pts)
    # Summed in index order (i - k .. i + k) so a plain C++ loop gives identical results.
    for off in range(-PATH_SMOOTH_HALF_WINDOW, PATH_SMOOTH_HALF_WINDOW + 1):
        use = np.abs(off) <= k
        acc[use] += pts[idx[use] + off]
    return acc / (2 * k + 1)[:, None]


def process_path(raw: np.ndarray) -> np.ndarray:
    """Resample ``raw`` (N, 2) to uniform arc-length spacing and smooth it; endpoints are kept."""
    raw = np.asarray(raw, dtype=np.float64).reshape(-1, 2)
    if len(raw) == 0:
        return raw.copy()
    pts = _drop_duplicates(raw)
    if len(pts) == 1:
        return pts.copy()
    return _smooth(_resample(pts))


def path_tangent_yaw(path: np.ndarray, idx: int) -> float:
    """Heading of the chord from ``idx`` to ``PATH_TANGENT_SPAN`` points ahead, clamped to the path."""
    m = len(path)
    a = max(0, min(idx, m - 1 - PATH_TANGENT_SPAN))
    b = min(a + PATH_TANGENT_SPAN, m - 1)
    return math.atan2(path[b][1] - path[a][1], path[b][0] - path[a][0])
