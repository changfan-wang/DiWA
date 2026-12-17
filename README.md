# DiWA

**Is Semantic Relevance Enough? Learning Discriminative Patch Weights Across Magnifications for Few-Shot Whole-Slide Classification**

A histologic pattern can match a diagnostic description and still occur in several tumor types. Discriminative Weighting and Aggregation (DiWA) separates the class a patch favors from the weight it receives in a slide prediction.

This repository provides NumPy tools for text-guided patch retrieval, patient-level support sampling, dual-magnification score fusion, and evaluation. Retrieval takes precomputed image and text embeddings. Fusion takes slide logits from the two branches.

## Quick start

Use Python 3.10 or newer. Run these commands from the repository root.

```bash
python -m pip install -e .
python examples/make_demo.py --output outputs/demo
python -m diwa retrieve outputs/demo/slide_20x.npz outputs/candidates.npz
python -m diwa split outputs/demo/cohort.npz outputs/split.npz --k 2 --seed 0
python -m diwa evaluate outputs/demo/scores_0.npz outputs/demo/scores_1.npz
```

The CPU example generates 30 synthetic slides in three classes. It uses initial text scores as the two inputs to fusion so you can inspect the interfaces and verify the calculations. The printed metrics describe these synthetic data. The retrieval example selects four patches per query from 320 patches. The split contains six support patients and 24 evaluation patients.

## Inputs and outputs

Use numeric NumPy arrays with zero-based class indices. Keep the same class order in both query banks and both score matrices. The CLI reads `.npz` archives with pickle disabled. The `retrieve` and `split` commands write new archives and refuse to overwrite existing files.

| Command | Input fields and shapes | Output |
| --- | --- | --- |
| `retrieve` | `patches [N,D]`, `names [C,D]`, `morphology [C,D]` | `indices [2,C,k]`, `similarity [2,C,k]`, `union [U]`, `initial_scores [C]` |
| `split` | `patient_ids [P]`, `labels [P]` | `support` and `evaluation` row indices |
| `evaluate` | `support_20x [S,C]`, `support_5x [S,C]`, `eval_20x [E,C]`, `eval_5x [E,C]`, `labels [E]` | JSON with per-split BACC and AUC, plus mean and sample SD for multiple splits |

Here `N` counts patches in one view, `D` is the embedding dimension, and `C` is the class count. The full cohort has `P = S + E` patients, with one slide per patient. Supply one evaluation archive per split of the same cohort and support size.

## Patch retrieval

For each class, the first query describes the diagnostic name and the second describes tissue morphology. Run retrieval separately at each magnification. The two views can contain different numbers of patches.

```python
import numpy as np
from diwa import retrieve

with np.load("outputs/demo/slide_20x.npz") as slide:
    candidates = retrieve(slide["patches"], slide["names"], slide["morphology"])

print(candidates.indices[0, 0])   # Name query for class 0
print(candidates.indices[1, 0])   # Morphology query for class 0
print(candidates.union)          # Unique rows in the original patch array
print(candidates.initial_scores)
```

Each query selects the top 1% of patches by cosine similarity, rounding the count up. Ties follow the original row order. A patch can appear in several ranked lists but occurs only once in the union. The initial score for a class is 20 times the average of its two query means.

## Patient splits

Use one unique string or integer ID per patient. Within each class the sampler draws `k` support patients without replacement. All remaining patients form the evaluation set. A seed determines a split for a fixed input order. Reuse the same split for both magnifications. The study compares 2, 4, 8, and 16 support patients per class over seeds 0 through 9.

## Score fusion and evaluation

Rows in the two support matrices must correspond to the same patients in the same order. The same rule applies to the evaluation matrices and labels. Check this alignment before exporting scores.

```python
import numpy as np
from diwa import classification_metrics, fuse

with np.load("outputs/demo/scores_0.npz") as split:
    scores = fuse(split["support_20x"], split["support_5x"],
                  split["eval_20x"], split["eval_5x"])
    print(classification_metrics(split["labels"], scores))
```

Each branch estimates a scale from its support slides by taking the median gap between the largest and smallest logits. A scale at or below `1e-12` defaults to one. Each evaluation row is centered across classes and divided by the corresponding support scale. The normalized 20× and 5× scores are combined with weights 2/3 and 1/3.

Balanced accuracy (BACC) is mean class recall. Binary ROC AUC uses the class 1 minus class 0 logit difference. Multiclass ROC AUC is the macro-average of one-vs-rest AUCs calculated from softmax probabilities. Metrics are fractions between zero and one. The summary uses equal split weights and sample standard deviation (`ddof=1`).

## Tests

```bash
python -m unittest discover -s tests -v
```
