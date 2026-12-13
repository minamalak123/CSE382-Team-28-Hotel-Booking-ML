from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.preprocess import make_model_pipeline

NAME = "logistic_regression"
SEARCH_SPACE = {
    "model__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
    "model__class_weight": [None, "balanced"],
}
N_ITER = 12


def build(seed: int, strict: bool = False) -> Pipeline:
    """Preprocessing + baseline Logistic Regression as one pipeline."""
    model = LogisticRegression(max_iter=1000, random_state=seed)
    return make_model_pipeline("classification", model, strict)