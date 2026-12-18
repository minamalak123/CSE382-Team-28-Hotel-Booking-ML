from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.features.preprocess import make_model_pipeline

NAME = "decision_tree"
SEARCH_SPACE = {
    "model__max_depth": [4, 6, 8, 10, 12, 15, 20, None],
    "model__min_samples_leaf": [1, 5, 10, 20, 50],
    "model__class_weight": [None, "balanced"],
}
N_ITER = 80


def build(seed: int, strict: bool = False) -> Pipeline:
    """Preprocessing + baseline Decision Tree (no depth limit) as one pipeline."""
    model = DecisionTreeClassifier(random_state=seed)
    return make_model_pipeline("classification", model, strict)