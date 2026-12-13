from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from src.features.preprocess import make_model_pipeline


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



def build_xgboost_v2(
    n_estimators: int = 400,
    learning_rate: float = 0.1,
    max_depth: int = 8,
    min_child_weight: float = 30,
    reg_lambda: float = 10,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    seed: int = 42
):
    booster = XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_child_weight=min_child_weight,
        reg_lambda=reg_lambda,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        random_state=seed,
        n_jobs=-1
    )

    return make_model_pipeline("regression", booster)