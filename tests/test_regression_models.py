import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from src.features.feature_lists import select_features
from src.regression.models import (BUILDERS, REFERENCES, YEAR, build_decision_tree, build_ridge,
                                   build_xgboost, make_pipeline, strict_drop)
from src.regression.tune import SPECS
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


def _features(pipe, X):
    return set(pipe["prep"].fit(X).get_feature_names_out())


def test_five_models_and_tuning_uses_the_same_ones():
    assert list(BUILDERS) == ["ridge", "decision_tree", "random_forest", "xgboost", "mlp"]
    assert list(SPECS) == list(BUILDERS)


def test_strict_drop_is_country_and_special_requests():
    assert strict_drop() == {"Country", "TotalOfSpecialRequests"}


@pytest.mark.parametrize("name", list(BUILDERS))
def test_dropping_year_removes_only_the_year(name, train_val):
    X, _ = select_features(train_val[0], "regression")
    full = _features(make_pipeline(name, {}, 42), X)
    no_year = _features(make_pipeline(name, {}, 42, keep_year=False), X)
    assert full - no_year == {"num__ArrivalDateYear"} and no_year <= full
    assert YEAR in X.columns                                  # the raw column stays in X


def test_strict_removes_only_the_uncertain_features(train_val):
    X, _ = select_features(train_val[0], "regression")
    full = _features(make_pipeline("xgboost", {}, 42), X)
    strict = _features(make_pipeline("xgboost", {}, 42, strict=True), X)
    removed = full - strict
    assert "num__TotalOfSpecialRequests" in removed and "num__ArrivalDateYear" not in removed
    assert all(c == "num__TotalOfSpecialRequests" or c.startswith("cat__Country_") for c in removed)


def test_tuned_params_survive_dropping_features():
    params = {"model__max_depth": 4, "prep__cat__onehot__min_frequency": 0.02}
    pipe = make_pipeline("xgboost", params, 42, keep_year=False, strict=True)
    assert pipe.get_params()["model__max_depth"] == 4
    assert pipe.get_params()["prep__cat__onehot__min_frequency"] == 0.02


def test_reference_models_are_fixed_and_not_tuned():
    assert [type(REFERENCES[n]()["model"]).__name__ for n in REFERENCES] == [
        "DummyRegressor", "LinearRegression"]
    assert all([s for s, _ in REFERENCES[n]().steps] == ["prep", "model"] for n in REFERENCES)
    assert not set(REFERENCES) & (set(BUILDERS) | set(SPECS))
