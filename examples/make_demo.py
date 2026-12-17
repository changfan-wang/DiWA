"""Generate a synthetic three-class cohort and text-based slide scores."""

import argparse
from pathlib import Path

import numpy as np

from diwa import patient_split, retrieve


def make_demo(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(17)
    classes, dim = 3, 32
    labels = np.repeat(np.arange(classes), 10)
    ids = np.array([f"sample-{i:02d}" for i in range(len(labels))])
    np.savez(output / "cohort.npz", patient_ids=ids, labels=labels)

    names = np.eye(classes, dim)
    morphology = names + rng.normal(scale=0.11, size=names.shape)
    scores = {}
    for view, count in (("20x", 320), ("5x", 120)):
        logits = []
        for i, c in enumerate(labels):
            patches = rng.standard_normal((count, dim))
            patches[:count // 5] += 0.95 * names[c]
            if i == 0:
                np.savez(output / f"slide_{view}.npz", patches=patches,
                         names=names, morphology=morphology)
            logits.append(retrieve(patches, names, morphology).initial_scores)
        scores[view] = np.stack(logits)

    for seed in range(2):
        support, evaluation = patient_split(ids, labels, k=2, seed=seed)
        np.savez(output / f"scores_{seed}.npz",
                 support_20x=scores["20x"][support], support_5x=scores["5x"][support],
                 eval_20x=scores["20x"][evaluation], eval_5x=scores["5x"][evaluation],
                 labels=labels[evaluation])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/demo"))
    make_demo(parser.parse_args().output)
