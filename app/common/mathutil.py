"""Small numerical helpers used by perception and tactics."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def linear_trend(ts: Sequence[float], vs: Sequence[float], min_samples: int = 3,
                 min_span: float = 0.5) -> Optional[tuple[float, float]]:
    """Least-squares slope of v(t). Returns (slope, quality in 0..1) or None.

    Quality combines sample count, time span and goodness of fit, and is used
    as the confidence of the inferred trend.
    """
    if len(ts) < min_samples:
        return None
    t = np.asarray(ts, dtype=float)
    v = np.asarray(vs, dtype=float)
    span = float(t.max() - t.min())
    if span < min_span:
        return None
    tc = t - t.mean()
    denom = float((tc * tc).sum())
    if denom <= 1e-12:
        return None
    # Theil-Sen slope (median of pairwise slopes): one bad OCR reading cannot swing the trend.
    i, j = np.triu_indices(len(t), 1)
    dt = t[j] - t[i]
    ok = dt > 1e-6
    if not ok.any():
        return None
    slope = float(np.median((v[j] - v[i])[ok] / dt[ok]))
    intercept = float(np.median(v - slope * tc))
    resid = v - (intercept + slope * tc)
    var_v = float(((v - v.mean()) ** 2).sum())
    r2 = 1.0 - float((resid ** 2).sum()) / var_v if var_v > 1e-12 else 1.0
    n_q = min(1.0, len(ts) / 8.0)
    span_q = min(1.0, span / 1.5)
    # A flat, noise-free series is a confident "no trend"; a noisy one is not.
    fit_q = max(0.2, r2) if abs(slope) * span > 1e-9 else 0.8
    return slope, float(np.clip(n_q * span_q * (0.4 + 0.6 * fit_q), 0.0, 1.0))


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v
