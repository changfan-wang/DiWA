# DiWA

Tools for few-shot whole-slide image classification.

## Files

| File | Purpose |
| --- | --- |
| `diwa/retrieval.py` | Ranks patches by similarity to text queries. |
| `diwa/splits.py` | Splits patients into support and evaluation sets. |
| `diwa/fusion.py` | Combines slide scores from 20× and 5× views. |
| `diwa/metrics.py` | Computes balanced accuracy and ROC AUC. |
| `diwa/__init__.py` | Exposes the Python API. |
| `diwa/__main__.py` | Runs the command-line interface. |
| `examples/make_demo.py` | Generates synthetic inputs. |
| `tests/test_pipeline.py` | Tests retrieval, patient splits, and fusion. |
| `tests/test_metrics.py` | Tests metrics and summary statistics. |
| `pyproject.toml` | Defines package dependencies and build settings. |

## Usage

Run from the repository root with Python 3.10 or later.

```bash
python -m pip install -e .
python examples/make_demo.py --output outputs/demo
python -m diwa retrieve outputs/demo/slide_20x.npz outputs/candidates.npz
python -m diwa split outputs/demo/cohort.npz outputs/split.npz --k 2 --seed 0
python -m diwa evaluate outputs/demo/scores_0.npz outputs/demo/scores_1.npz
python -m unittest discover -s tests
```
