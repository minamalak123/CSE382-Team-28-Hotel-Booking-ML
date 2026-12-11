import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from src.regression.models import build_xgboost
from src.features.feature_lists import select_features
from src.regression.models import build_decision_tree, build_ridge
from tests.test_preprocess import fake_bookings


@pytest.fixture(scope="module")
def train_val():
    df = fake_bookings()
    return df.iloc[:800].copy(), df.iloc[800:].copy()


def test_default_ridge_is_the_library_baseline():
    pipe = build_ridge()
    assert [name for name, _ in pipe.steps] == ["prep", "model"]
    assert isinstance(pipe["model"], Ridge) and pipe["model"].alpha == 1.0


def test_alpha_is_reachable_as_model__alpha():
    assert build_ridge(alpha=10).get_params()["model__alpha"] == 10


def test_ridge_pipeline_fits_and_predicts_on_raw_features(train_val):
    train, val = train_val
    X_tr, y_tr = select_features(train, "regression")
    X_va, _ = select_features(val, "regression")
    pred = build_ridge().fit(X_tr, y_tr).predict(X_va)
    assert pred.shape == (len(val),) and np.isfinite(pred).all()


def test_bigger_alpha_shrinks_the_weight_vector(train_val):
    train, _ = train_val
    X_tr, y_tr = select_features(train, "regression")
    small = build_ridge(alpha=0.001).fit(X_tr, y_tr)["model"].coef_
    large = build_ridge(alpha=1000).fit(X_tr, y_tr)["model"].coef_
    assert np.linalg.norm(large) < np.linalg.norm(small)


def test_default_tree_is_the_library_baseline():
    model = build_decision_tree()["model"]
    assert isinstance(model, DecisionTreeRegressor)
    assert model.get_params() == DecisionTreeRegressor(random_state=42).get_params()


def test_tree_settings_are_reachable_for_tuning():
    params = build_decision_tree(
        max_depth=5, min_samples_split=10, min_samples_leaf=3).get_params()
    assert params["model__max_depth"] == 5
    assert params["model__min_samples_split"] == 10
    assert params["model__min_samples_leaf"] == 3


def test_tree_respects_max_depth_and_is_repeatable(train_val):
    train, val = train_val
    X_tr, y_tr = select_features(train, "regression")
    X_va, _ = select_features(val, "regression")
    first = build_decision_tree(max_depth=3).fit(X_tr, y_tr)
    second = build_decision_tree(max_depth=3).fit(X_tr, y_tr)
    assert first["model"].get_depth() <= 3
    assert np.array_equal(first.predict(X_va), second.predict(X_va))
def test_default_xgboost_is_the_library_baseline():
    model = build_xgboost()["model"]
    assert isinstance(model, XGBRegressor)
    lib = XGBRegressor(random_state=42, n_jobs=-1).get_params()
    assert model.get_params() == lib


def test_xgboost_settings_are_reachable_for_tuning():
    params = build_xgboost(n_estimators=200, learning_rate=0.05, max_depth=4,
                           subsample=0.8, colsample_bytree=0.7).get_params()
    assert params["model__n_estimators"] == 200
    assert params["model__learning_rate"] == 0.05
    assert params["model__max_depth"] == 4
    assert params["model__subsample"] == 0.8
    assert params["model__colsample_bytree"] == 0.7


def test_xgboost_fits_predicts_and_is_repeatable(train_val):
    train, val = train_val
    X_tr, y_tr = select_features(train, "regression")
    X_va, _ = select_features(val, "regression")
    first = build_xgboost(n_estimators=20, max_depth=3).fit(X_tr, y_tr)
    second = build_xgboost(n_estimators=20, max_depth=3).fit(X_tr, y_tr)
    pred = first.predict(X_va)
    assert [n for n, _ in first.steps] == ["prep", "model"]
    assert pred.shape == (len(val),) and np.isfinite(pred).all()
    assert np.allclose(pred, second.predict(X_va))
