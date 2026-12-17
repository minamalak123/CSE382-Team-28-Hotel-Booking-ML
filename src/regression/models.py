from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from src.features.feature_lists import get_feature_lists
from src.features.preprocess import make_model_pipeline
from sklearn.neural_network import MLPRegressor


def build_mean_predictor():
    return make_model_pipeline("regression", DummyRegressor())


def build_linear_regression():
    return make_model_pipeline("regression", LinearRegression())


def build_ridge(alpha: float = 1.0):
    return make_model_pipeline("regression", Ridge(alpha=alpha))


def build_decision_tree(
    max_depth=None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    seed: int = 42
):
    tree = DecisionTreeRegressor(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=seed
    )

    return make_model_pipeline("regression", tree)


def build_random_forest(
    n_estimators: int = 100,
    max_depth=None,
    min_samples_leaf: int = 1,
    max_features: float = 1.0,
    seed: int = 42
):
    forest = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        bootstrap=True,
        random_state=seed,
        n_jobs=-1
    )

    return make_model_pipeline("regression", forest)
def build_xgboost(
    n_estimators=None,
    learning_rate=None,
    max_depth=None,
    subsample=None,
    colsample_bytree=None,
    seed: int = 42
):
    booster = XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        random_state=seed,
        n_jobs=-1
    )

    return make_model_pipeline("regression", booster)



def build_mlp(
    hidden_layer_sizes=(64, 32),
    alpha: float = 1e-3,
    learning_rate_init: float = 1e-3,
    batch_size: int = 256,
    max_iter: int = 200,
    seed: int = 42
):
    mlp = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        alpha=alpha,                      
        learning_rate_init=learning_rate_init,
        batch_size=batch_size,
        max_iter=max_iter,
        early_stopping=True,              
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=seed
    )

    return make_model_pipeline("regression", mlp)


BUILDERS = {
    "ridge": lambda seed: build_ridge(),
    "decision_tree": lambda seed: build_decision_tree(seed=seed),
    "random_forest": lambda seed: build_random_forest(seed=seed),
    "xgboost": lambda seed: build_xgboost(seed=seed),
    "mlp": lambda seed: build_mlp(seed=seed),
}

# Fixed reference models: not tuned and not part of the model selection.
REFERENCES = {
    "mean_predictor": build_mean_predictor,
    "linear_regression": build_linear_regression,
}

YEAR = "ArrivalDateYear"


def strict_drop() -> set:
    """Columns the strict feature list leaves out (the 'uncertain' tier in feature_lists.py)."""
    normal = get_feature_lists("regression")
    strict = get_feature_lists("regression", strict=True)
    return {c for part in ("numeric", "categorical") for c in normal[part] if c not in strict[part]}


def make_pipeline(name, params, seed, keep_year=True, strict=False, drop=()):
    """Model `name` with the given (tuned) params, optionally without the year, strict features
    or any other listed columns (`drop`)."""
    pipe = BUILDERS[name](seed).set_params(**params)
    drop = set(drop)
    if not keep_year:
        drop.add(YEAR)
    if strict:
        drop |= strict_drop()
    if drop:
        # Columns no transformer lists are dropped, so only the feature lists change.
        pipe.set_params(prep__transformers=[
            (n, t, [c for c in cols if c not in drop]) for n, t, cols in pipe["prep"].transformers])
    return pipe
