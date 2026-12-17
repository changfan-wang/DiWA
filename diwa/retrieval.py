"""Text-guided patch retrieval for a single slide at one magnification."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Candidates:
    """The first two axes are query family (name, morphology) and class."""

    indices: np.ndarray  # [2, C, k] in decreasing similarity order
    similarity: np.ndarray  # [2, C, k] aligned with indices

    @property
    def union(self) -> np.ndarray:
        """Sorted indices in the original patch array, with duplicates removed."""
        return np.unique(self.indices)

    @property
    def initial_scores(self) -> np.ndarray:
        """Text-based slide scores before any learned adjustment."""
        return 20.0 * self.similarity.mean(axis=(0, 2), dtype=np.float64)


def _unit_rows(array, name):
    array = np.asarray(array)
    if array.ndim != 2 or not all(array.shape) or array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a non-empty real matrix")
    x = array.astype(np.float32, copy=False)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError(f"{name} contains a zero or non-finite vector")
    return x / norms


def retrieve(patches, names, morphology) -> Candidates:
    """Rank each query separately, selecting ceil(1% of N) patches per query.

    patches has shape [N, D]. Both text matrices have shape [C, D] in
    the same class order. Ties favor earlier rows of the original bag.
    """
    x = _unit_rows(patches, "patches")
    a = _unit_rows(names, "names")
    b = _unit_rows(morphology, "morphology")
    if a.shape != b.shape or len(a) < 2 or x.shape[1] != a.shape[1]:
        raise ValueError("Expected patches [N,D] and two query banks [C,D], C >= 2")
    k = (len(x) + 99) // 100
    indices = np.empty((2, len(a), k), dtype=np.int64)
    similarity = np.empty(indices.shape, dtype=np.float32)
    for family, queries in enumerate((a, b)):
        scores = x @ queries.T
        for c, column in enumerate(scores.T):
            order = np.argsort(-column, kind="stable")[:k]
            indices[family, c] = order
            similarity[family, c] = column[order]
    return Candidates(indices, similarity)
