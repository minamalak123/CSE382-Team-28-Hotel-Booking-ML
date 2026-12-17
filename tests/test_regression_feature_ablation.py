import json

import numpy as np
import pytest
from sklearn.model_selection import KFold

from src.features.feature_lists import select_features
from src.regression import ablations
from src.regression.models import YEAR, make_pipeline, strict_drop
from tests.test_preprocess import fake_bookings

PARAMS = {"model__n_estimators": 20, "model__max_depth": 3}


@pytest.fixture(scope="module")
def data():
    df = fake_bookings(300)
    X, y = select_features(df.iloc[:240], "regression")
    X_val, y_val = select_features(df.iloc[240:], "regression")
    return X, y, list(KFold(5, shuffle=True, random_state=0).split(X)), X_val, y_val


def _saved(rmse, mae=(1.0,) * 5, r2=(0.5,) * 5, gap=3.0):
    return {"best_params": PARAMS, "r2_gap_percentage_points": gap, "mean_cv_fit_seconds": 1.0,
            "best_cv": {"rmse": {"folds": list(rmse)}, "mae": {"folds": list(mae)},
                        "r2": {"folds": list(r2)}}}


def test_three_configs_drop_the_right_columns():
    c = ablations.FEATURE_CONFIGS
    assert list(c) == ["standard", "no_special_requests", "strict"]
    assert c["standard"] == set() and c["no_special_requests"] == {"TotalOfSpecialRequests"}
    assert c["strict"] == strict_drop() == {"Country", "TotalOfSpecialRequests"}
    assert all(YEAR not in d for d in c.values())             # the year stays in every config


def test_dropping_special_requests_keeps_country(data):
    X = data[0]
    names = set(make_pipeline("xgboost", {}, 42, drop={"TotalOfSpecialRequests"})["prep"]
                .fit(X).get_feature_names_out())
    assert "num__TotalOfSpecialRequests" not in names
    assert any(n.startswith("cat__Country_") for n in names) and "num__ArrivalDateYear" in names


def test_standard_reuses_the_saved_cv_and_the_others_are_fresh(data):
    X, y, folds, X_val, y_val = data
    df = ablations.feature_ablation(X, y, folds, X_val, y_val, _saved([10, 11, 12, 13, 14]), 42)
    assert df["config"].tolist() == ["standard", "no_special_requests", "strict"]
    assert df["cv_source"].tolist() == ["tuning", "fresh", "fresh"]
    std = df.iloc[0]
    assert [std[f"cv_rmse_fold{k}"] for k in range(5)] == [10, 11, 12, 13, 14]
    assert std["cv_RMSE_mean"] == 12 and std["r2_gap_percentage_points"] == 3.0
    assert df["dropped"].tolist() == ["none", "TotalOfSpecialRequests",
                                      "Country, TotalOfSpecialRequests"]
    assert df["year_in_features"].all()
    assert np.isfinite(df[["val_RMSE", "val_MAE", "val_R2"]].to_numpy(float)).all()


def test_fresh_cv_matches_fitting_each_fold_by_hand(data):
    X, y, folds, X_val, y_val = data
    df = ablations.feature_ablation(X, y, folds, X_val, y_val, _saved([0] * 5), 42)
    pipe = make_pipeline("xgboost", PARAMS, 42, drop=strict_drop())
    for k, (fit, score) in enumerate(folds):
        pred = pipe.fit(X.iloc[fit], y.iloc[fit]).predict(X.iloc[score])
        rmse = np.sqrt(np.mean((pred - y.iloc[score]) ** 2))
        assert df.iloc[2][f"cv_rmse_fold{k}"] == pytest.approx(rmse, rel=1e-5)


def test_differences_are_config_minus_standard(data):
    X, y, folds, X_val, y_val = data
    df = ablations.feature_ablation(X, y, folds, X_val, y_val, _saved([10, 11, 12, 13, 14]), 42)
    std, strict = df.iloc[0], df.iloc[2]
    d = np.array([strict[f"cv_rmse_fold{k}"] - std[f"cv_rmse_fold{k}"] for k in range(5)])
    assert strict["cv_RMSE_diff_mean"] == pytest.approx(d.mean())
    assert strict["cv_RMSE_diff_se"] == pytest.approx(d.std(ddof=1) / 5 ** 0.5)
    assert json.loads(strict["cv_rmse_diff_folds"]) == pytest.approx(d.tolist())
    assert strict["val_RMSE_diff"] == pytest.approx(strict["val_RMSE"] - std["val_RMSE"])
    assert std["cv_RMSE_diff_mean"] == 0 and std["val_RMSE_diff"] == 0


def test_standard_validation_is_reused_when_given(data):
    X, y, folds, X_val, y_val = data
    val = {"MAE": 1.0, "MSE": 4.0, "RMSE": 2.0, "R2": 0.5}
    df = ablations.feature_ablation(X, y, folds, X_val, y_val, _saved([10] * 5), 42, val)
    assert df["val_source"].tolist() == ["compare", "fresh", "fresh"]
    assert df.iloc[0]["val_RMSE"] == 2.0

