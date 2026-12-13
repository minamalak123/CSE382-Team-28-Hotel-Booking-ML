"""
knn.py - K-Nearest Neighbors classifier for IsCanceled.

Baseline = scikit-learn defaults (k=5, uniform votes, Euclidean distance).
KNN has no class_weight, so class imbalance is handled only through F1 scoring.
KNN is deterministic, so `seed` is accepted to keep the shared build() shape but unused.

Complexity (n train rows, q rows to predict, p model columns ≈ 107, brute force):
  fit      Time O(n · p)       Space O(n · p)   (it just stores the scaled training rows)
  predict  Time O(q · n · p)   Space O(n · p) + one chunk of the q × n distance matrix
Prediction is the slow part, which is why N_ITER stays small.
"""
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.features.preprocess import make_model_pipeline

NAME = "knn"

SEARCH_SPACE: dict[str, list] = {
    "model__n_neighbors": [5, 11, 21, 31, 51],
    "model__weights": ["uniform", "distance"],
    "model__p": [1, 2],
}

N_ITER = 10


def build(seed: int, strict: bool = False) -> Pipeline:
    """Return preprocessing + an untuned KNN as one pipeline (seed unused, see above)."""
    model = KNeighborsClassifier()
    return make_model_pipeline("classification", model, strict)
