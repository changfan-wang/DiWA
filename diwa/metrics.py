"""Slide-level metrics for one evaluation split and summaries across splits."""

from collections.abc import Iterable, Mapping

import numpy as np
from numpy.typing import ArrayLike


def _binary_auc(positive: np.ndarray, scores: np.ndarray) -> float:
    """Count positive-negative wins, awarding half credit for tied scores."""
    negatives = np.sort(scores[~positive])
    positives = scores[positive]
    lower = np.searchsorted(negatives, positives, side="left")
    upper = np.searchsorted(negatives, positives, side="right")
    return float((lower.mean() + upper.mean()) / (2 * negatives.size))


def classification_metrics(y_true: ArrayLike, logits: ArrayLike) -> dict[str, float]:
    """Return balanced accuracy and ROC AUC as fractions in [0, 1].

    Each of the N labels is a zero-based integer indexing a column of the
    (N, C) logit matrix. Every class must have at least one evaluation slide.
    Tied predictions select the lowest column index, as in NumPy argmax.
    Binary AUC uses the class 1 minus class 0 logit difference. Multiclass
    AUC averages one-vs-rest AUCs computed from softmax probabilities.
    """
    labels = np.asarray(y_true)
    scores = np.asarray(logits)
    if scores.ndim != 2 or scores.shape[1] < 2:
        raise ValueError("logits must have shape (N, C) with C >= 2")
    n, classes = scores.shape
    if labels.shape != (n,) or labels.dtype.kind not in "iu":
        raise ValueError("y_true must contain one integer label per slide")
    if scores.dtype.kind not in "iuf" or not np.isfinite(scores).all():
        raise ValueError("logits must contain finite real numbers")
    if np.any(labels < 0) or np.any(labels >= classes):
        raise ValueError("labels must index the columns of logits")

    labels = labels.astype(np.intp, copy=False)
    counts = np.bincount(labels, minlength=classes)
    if np.any(counts == 0):
        raise ValueError("every class must be present in the evaluation split")

    correct = labels == scores.argmax(axis=1)
    hits = np.bincount(labels[correct], minlength=classes)
    bacc = float(np.mean(hits / counts))

    scores = scores.astype(np.float64, copy=False)
    if classes == 2:
        # A common positive scale preserves ranks and avoids overflow on subtraction.
        if np.abs(scores).max() > np.finfo(np.float64).max / 2:
            scores = scores * 0.5
        auc = _binary_auc(labels == 1, scores[:, 1] - scores[:, 0])
    else:
        # Very negative shifts may round to -inf, giving probability zero.
        with np.errstate(over="ignore", under="ignore"):
            probs = np.exp(scores - scores.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
        auc = float(np.mean([_binary_auc(labels == c, probs[:, c]) for c in range(classes)]))
    return {"bacc": bacc, "auc": auc}


def summarize(results: Iterable[Mapping[str, float]]) -> dict[str, dict[str, float]]:
    """Give each split equal weight and return its metrics' mean and sample SD."""
    rows = list(results)
    if len(rows) < 2:
        raise ValueError("sample SD requires at least two splits")
    summary = {}
    for key in ("bacc", "auc"):
        if any(not isinstance(row, Mapping) or key not in row for row in rows):
            raise ValueError(f"each split must include {key}")
        values = np.asarray([row[key] for row in rows])
        if values.ndim != 1 or values.dtype.kind not in "iuf":
            raise ValueError(f"{key} must be a real number for each split")
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError(f"{key} must contain finite fractions in [0, 1]")
        summary[key] = {
            "mean": float(values.mean(dtype=np.float64)),
            "sd": float(values.std(dtype=np.float64, ddof=1)),
        }
    return summary
