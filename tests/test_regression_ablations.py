import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from src.features.feature_lists import select_features
from src.regression import ablations
from src.regression.tune import SPECS
from tests.test_preprocess import fake_bookings


@pytest.fixture(scope="module")
def data():
    df = fake_bookings(300)
    df.loc[::10, "ADR"] = 0.0                                # zero-ADR rows in every part
    X, y = select_features(df.iloc[:240], "regression")
    X_val, y_val = select_features(df.iloc[240:], "regression")
    folds = list(KFold(5, shuffle=True, random_state=0).split(X))
    return X, y, folds, X_val, y_val


def _saved(rmse_folds):
    return {"best_params": {"model__alpha": 1.0}, "fold_fingerprint": "abc",
            "best_cv": {"rmse": {"folds": list(rmse_folds)}}}


class Spy:
    """Stands in for a pipeline: records what it is fitted on."""
    def fit(self, X, y):
        self.n_fit, self.y_fit = len(X), y.to_numpy()
        return self

    def predict(self, X):
        return np.full(len(X), 100.0)


def test_there_are_22_configs():
    cfgs = ablations.CONFIGS
    assert len(cfgs) == len(set(cfgs)) == 22
    assert sorted(c[1:] for c in cfgs if c[0] == "ridge") == [(False, True), (True, True)]
    for m in ("decision_tree", "random_forest", "xgboost", "xgboost_v2", "mlp"):
        assert sorted(c[1:] for c in cfgs if c[0] == m) == [
            (False, False), (False, True), (True, False), (True, True)]


@pytest.mark.parametrize("name", list(SPECS))
def test_dropping_year_changes_only_the_feature_list(name, data):
    X = data[0]
    with_year = ablations.make_pipeline(name, {}, 42, True)["prep"].fit(X)
    without = ablations.make_pipeline(name, {}, 42, False)["prep"].fit(X)
    a, b = set(with_year.get_feature_names_out()), set(without.get_feature_names_out())
    assert a - b == {"num__ArrivalDateYear"}
    assert b <= a
    assert "ArrivalDateYear" in X.columns                    # the raw column is still there


def test_zero_rows_leave_only_the_fitting_part(data):
    X, y = data[0], data[1]
    spy = Spy()
    n, m = ablations._fit_score(spy, X.iloc[:200], y.iloc[:200], X.iloc[200:], y.iloc[200:], False)
    assert n == spy.n_fit == int((y.iloc[:200] != 0).sum()) < 200
    assert (spy.y_fit != 0).all()
    assert m["all_n"] == 40 and m["zero_n"] == int((y.iloc[200:] == 0).sum()) > 0   # scoring untouched
    assert m["zero_mean_pred"] == 100.0

    n_all, _ = ablations._fit_score(Spy(), X.iloc[:200], y.iloc[:200], X.iloc[200:], y.iloc[200:], True)
    assert n_all == 200


def test_run_config_counts_and_identical_scoring_parts(data):
    X, y, folds, X_val, y_val = data
    kept = ablations.run_config("ridge", True, True, _saved([0] * 5), 42, data)
    dropped = ablations.run_config("ridge", False, True, _saved([0] * 5), 42, data)
    assert json.loads(kept["n_fit_per_fold"]) == [len(f) for f, _ in folds]
    assert all(d < k for d, k in zip(json.loads(dropped["n_fit_per_fold"]),
                                     json.loads(kept["n_fit_per_fold"])))
    assert kept["n_fit_final"] == len(X) and dropped["n_fit_final"] < len(X)
    for row in (kept, dropped):                             
        assert row["cv_zero_rows_scored"] == int((y == 0).sum())
        assert row["val_all_n"] == len(X_val) and row["val_zero_n"] == int((y_val == 0).sum())
    assert "tuning_rmse_max_abs_diff" in kept and "tuning_rmse_max_abs_diff" not in dropped


def test_matches_the_tuning_record_for_the_baseline_setup(data):
    first = ablations.run_config("ridge", True, True, _saved([0] * 5), 42, data)
    folds = [first[f"cv_rmse_fold{k}"] for k in range(5)]
    again = ablations.run_config("ridge", True, True, _saved(folds), 42, data)
    assert again["tuning_rmse_max_abs_diff"] == pytest.approx(0, abs=1e-9)


def test_paired_differences(data):
    rows = [ablations.run_config("ridge", z, True, _saved([0] * 5), 42, data) for z in (True, False)]
    df = pd.DataFrame(rows)
    out = ablations._paired(df, "zero_adr_in_training", ["model", "year_in_features"])
    assert len(out) == 1
    with_, without = rows
    diffs = np.array([without[f"cv_rmse_fold{k}"] - with_[f"cv_rmse_fold{k}"] for k in range(5)])
    assert out.loc[0, "rmse_diff_mean"] == pytest.approx(diffs.mean())
    assert out.loc[0, "rmse_diff_se"] == pytest.approx(diffs.std(ddof=1) / 5 ** 0.5)
    assert json.loads(out.loc[0, "rmse_diff_folds"]) == pytest.approx(diffs.tolist())
    assert ablations._paired(df, "year_in_features", ["model", "zero_adr_in_training"]).empty