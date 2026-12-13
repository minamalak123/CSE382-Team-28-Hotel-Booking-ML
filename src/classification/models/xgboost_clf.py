from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features.preprocess import make_model_pipeline

NAME = "xgboost"
SEARCH_SPACE = {
    "model__n_estimators": [100, 200, 300, 500],
    "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
    "model__max_depth": [3, 4, 6, 8, 10],
    "model__min_child_weight": [1, 3, 5],
    "model__subsample": [0.7, 0.85, 1.0],
    "model__colsample_bytree": [0.6, 0.8, 1.0],
    "model__reg_lambda": [1.0, 5.0],
    "model__scale_pos_weight": [1.0, 1.39],
}
N_ITER = 30


def build(seed: int, strict: bool = False) -> Pipeline:
    """Preprocessing + baseline XGBoost as one pipeline."""
    model = XGBClassifier(random_state=seed, n_jobs=1)
    return make_model_pipeline("classification", model, strict)