"""Work with local NumPy archives using python -m diwa."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import classification_metrics, fuse, patient_split, retrieve, summarize


def _save(path, **arrays):
    if path.suffix != ".npz":
        raise ValueError("output path must end in .npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def _retrieve(args):
    with np.load(args.input, allow_pickle=False) as data:
        result = retrieve(data["patches"], data["names"], data["morphology"])
    _save(args.output, indices=result.indices, similarity=result.similarity,
          union=result.union, initial_scores=result.initial_scores)
    return {"candidates": len(result.union), "patches_per_query": result.indices.shape[-1]}


def _split(args):
    with np.load(args.input, allow_pickle=False) as data:
        support, evaluation = patient_split(
            data["patient_ids"], data["labels"], k=args.k, seed=args.seed
        )
    _save(args.output, support=support, evaluation=evaluation)
    return {"support": len(support), "evaluation": len(evaluation)}


def _evaluate(args):
    if len(set(p.resolve() for p in args.files)) != len(args.files):
        raise ValueError("Pass each split file only once")
    rows = []
    for path in args.files:
        with np.load(path, allow_pickle=False) as data:
            logits = fuse(data["support_20x"], data["support_5x"],
                          data["eval_20x"], data["eval_5x"])
            rows.append(classification_metrics(data["labels"], logits))
    result = {"splits": rows}
    if len(rows) > 1:
        result["summary"] = summarize(rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    retrieval = commands.add_parser("retrieve", help="Rank patches for a single slide")
    split = commands.add_parser("split", help="Choose support patients for a single split")
    for command in (retrieval, split):
        command.add_argument("input", type=Path)
        command.add_argument("output", type=Path)
    retrieval.set_defaults(run=_retrieve)
    split.add_argument("--k", type=int, required=True)
    split.add_argument("--seed", type=int, default=0)
    split.set_defaults(run=_split)
    evaluate = commands.add_parser("evaluate", help="Combine slide logits and report BACC and AUC")
    evaluate.add_argument("files", type=Path, nargs="+", help="One .npz file per split")
    evaluate.set_defaults(run=_evaluate)
    args = parser.parse_args()
    try:
        result = args.run(args)
    except (KeyError, ValueError, OSError, EOFError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
