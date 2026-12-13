"""
random_forest.py - Random Forest classifier for IsCanceled.

Baseline = scikit-learn defaults (100 trees, no depth limit), the untuned config.
SEARCH_SPACE is what tune.py samples from; keys follow the "model__<param>"
naming because the estimator sits in the "model" step of the pipeline.

Complexity (n train rows, p model columns after one-hot ≈ 107, T trees,
m = features tried per split, d = tree depth):
  fit      Time O(T · m · n log n)   Space O(T · n)  (worst case: one leaf per row)
  predict  Time O(T · d) per row     Space O(1) extra per row
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.features.preprocess import make_model_pipeline

NAME = "random_forest"

SEARCH_SPACE: dict[str, list] = {
    "model__n_estimators": [200, 300, 500],
    "model__max_depth": [None, 10, 20, 30],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", "log2", 0.3],
    "model__class_weight": [None, "balanced"],
}

N_ITER = 25


def build(seed: int, strict: bool = False) -> Pipeline:
    """Return preprocessing + an untuned Random Forest as one pipeline.

    n_jobs=1 on purpose: the search already runs folds in parallel (agreements v2).
    """
    model = RandomForestClassifier(random_state=seed, n_jobs=1)
    return make_model_pipeline("classification", model, strict)
