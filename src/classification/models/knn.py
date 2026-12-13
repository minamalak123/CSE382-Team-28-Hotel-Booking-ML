"""
knn.py - K-Nearest Neighbors classifier for IsCanceled.

Baseline = scikit-learn defaults (k=5, uniform votes, Euclidean distance).
KNN has no class_weight, so class imbalance is handled only through F1 scoring.
KNN is deterministic, so `seed` is accepted to keep the shared build() shape but unused.

Complexity (n train rows, q rows to predict, p model columns ≈ 107, brute force):
  fit      Time O(n · p)       Space O(n · p)   (it just stores the scaled training rows)
  predict  Time O(q · n · p)   Space O(n · p) + one chunk of the q × n distance matrix
Prediction is the slow part. The grid is only 24 settings (6 · 2 · 2), so N_ITER = 24
makes tune.py search all of them (GridSearchCV). k = 5 (the default) is already the baseline;
the range reaches 101 because k = 51, the old maximum, won the first dry run.
"""
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.features.preprocess import make_model_pipeline

NAME = "knn"

SEARCH_SPACE: dict[str, list] = {
    "model__n_neighbors": [11, 21, 31, 51, 75, 101],
    "model__weights": ["uniform", "distance"],
    "model__p": [1, 2],
}

N_ITER = 24


def build(seed: int, strict: bool = False) -> Pipeline:
    """Return preprocessing + an untuned KNN as one pipeline (seed unused, see above)."""
    model = KNeighborsClassifier()
    return make_model_pipeline("classification", model, strict)
