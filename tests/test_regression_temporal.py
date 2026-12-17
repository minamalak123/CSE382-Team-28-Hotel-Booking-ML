import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.feature_lists import select_features
from src.regression import temporal
from src.regression.models import BUILDERS, YEAR, make_pipeline
from tests.test_preprocess import fake_bookings

SUMMARY = {"ridge": {"best_params": {"model__alpha": 10.0}},
           "decision_tree": {"best_params": {"model__max_depth": 3}},
           "random_forest": {"best_params": {"model__n_estimators": 10}},
           "xgboost": {"best_params": {"model__n_estimators": 20, "model__max_depth": 3}},
           "mlp": {"best_params": {"model__hidden_layer_sizes": [8], "model__max_iter": 50}}}


@pytest.fixture(scope="module")
def parts():
    return temporal.split_by_year(*select_features(fake_bookings(300), "regression"))


@pytest.fixture(scope="module")
def rows(parts):
    return temporal.temporal_rows(SUMMARY, *parts, seed=42)


def test_fit_years_are_strictly_earlier_than_the_scoring_year(parts):
    (X_fit, _), (X_score, _) = parts
    assert set(X_fit[YEAR]) <= {2015, 2016} and set(X_score[YEAR]) == {2017}
    assert len(X_fit) + len(X_score) == 300


def test_all_five_models_with_and_without_the_year(rows):
    assert len(rows) == 10 and rows["model"].unique().tolist() == list(BUILDERS)
    for name in BUILDERS:
        assert sorted(rows.loc[rows["model"] == name, "year_in_features"]) == [False, True]


def test_metrics_bias_and_naive_baseline_by_hand(parts):
    fit, score = parts
    row = temporal.run("ridge", False, {"model__alpha": 10.0}, 42, fit, score)
    pred = make_pipeline("ridge", {"model__alpha": 10.0}, 42, keep_year=False).fit(*fit).predict(score[0])
    y = score[1].to_numpy()
    assert row["RMSE"] == pytest.approx(np.sqrt(np.mean((pred - y) ** 2)))
    assert row["MSE"] == pytest.approx(row["RMSE"] ** 2) and row["MAE"] > 0
    assert row["bias"] == pytest.approx(np.mean(pred - y))
    assert row["naive_RMSE"] == pytest.approx(np.sqrt(np.mean((y - fit[1].mean()) ** 2)))
    assert row["naive_bias"] == pytest.approx(fit[1].mean() - y.mean())
    assert (row["n_fit"], row["n_score"]) == (len(fit[0]), len(score[0]))


def test_random_cv_is_added_only_when_folds_and_params_match(rows):
    def ref(fp, alpha):
        return pd.DataFrame([{"model": "ridge", "year_in_features": True, "fold_fingerprint": fp,
                              "hyperparameters": json.dumps({"model__alpha": alpha}),
                              "cv_RMSE_mean": 5.0, "cv_RMSE_se": 0.5}])
    out = temporal.add_random_cv(rows, ref("fp", 10.0), "fp").set_index(["model", "year_in_features"])
    assert out.loc[("ridge", True), "random_cv_RMSE"] == 5.0
    assert out.loc[("ridge", True), "temporal_minus_random_cv_RMSE"] == pytest.approx(
        out.loc[("ridge", True), "RMSE"] - 5.0)
    assert np.isnan(out.loc[("ridge", False), "random_cv_RMSE"])
    for bad in (ref("other", 10.0), ref("fp", 1.0), None):
        assert temporal.add_random_cv(rows, bad, "fp")["random_cv_RMSE"].isna().all()


def test_no_obsolete_zero_adr_or_v2_logic():
    text = Path("src/regression/temporal.py").read_text(encoding="utf-8")
    assert "xgboost_v2" not in text and "zero" not in text.lower() and "_all_" not in text
