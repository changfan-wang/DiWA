"""Slide-level score normalization and fusion across magnifications."""

import numpy as np


def _scores(x):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] < 2 or len(x) == 0 or x.dtype.kind not in "fiu":
        raise ValueError("Expected a non-empty real matrix with at least two classes")
    x = x.astype(np.float64, copy=False)
    if not np.isfinite(x).all():
        raise ValueError("Scores must be finite")
    return x


def _paired(high, low):
    high, low = _scores(high), _scores(low)
    if high.shape != low.shape:
        raise ValueError("The two branches must have matching slide and class counts")
    return high, low


def _scale(support):
    scale = float(np.median(np.ptp(support, axis=1)))
    if not np.isfinite(scale):
        raise ValueError("Invalid support score range")
    return 1.0 if scale <= 1e-12 else scale


def fuse(support_20x, support_5x, eval_20x, eval_5x):
    """Normalize using support-only statistics, then combine predictions 2:1.

    Rows must correspond to the same slides across magnifications, and
    class columns must follow one shared order across all four matrices.
    """
    sh, sl = _paired(support_20x, support_5x)
    high, low = _paired(eval_20x, eval_5x)
    if sh.shape[1] != high.shape[1]:
        raise ValueError("Support and evaluation class counts differ")
    u_high = (high - high.mean(axis=1, keepdims=True)) / _scale(sh)
    u_low = (low - low.mean(axis=1, keepdims=True)) / _scale(sl)
    return (2.0 * u_high + u_low) / 3.0
