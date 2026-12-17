"""Class-balanced support sampling with one slide per patient."""

import numpy as np


def patient_split(patient_ids, labels, *, k, seed):
    """Return support and evaluation row indices for a fixed cohort order.

    The input roster has one row per patient. Reuse the same indices for
    both magnifications and every method in a comparison.
    """
    ids, y = np.asarray(patient_ids), np.asarray(labels)
    if y.ndim != 1 or y.shape != ids.shape or y.dtype.kind not in "iu":
        raise ValueError("Supply one integer label per patient")
    if ids.dtype.kind not in "iUu" or (ids.dtype.kind == "U" and np.any(np.char.strip(ids) == "")):
        raise ValueError("Patient IDs must be nonempty strings or integers")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Expected one row per patient, found duplicate IDs")
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2 or not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("Labels must be contiguous integers starting at zero")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 0 < k < counts.min():
        raise ValueError("Each class needs k support patients and at least one evaluation patient")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError("Use an integer seed in [0, 2**32)")
    # Retain the class order and RandomState sampling convention of the experiments.
    rng = np.random.RandomState(seed)
    support = np.concatenate([
        rng.choice(np.flatnonzero(y == c), size=k, replace=False) for c in classes
    ])
    evaluation = np.setdiff1d(np.arange(len(ids)), support)
    return support, evaluation
