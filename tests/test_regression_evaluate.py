import math
import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from src.regression.evaluate import (fold_summary, regression_metrics, subgroup_metrics,
                                     time_fit_predict)

Y, P = [0, 100, 200], [10, 90, 230]          # misses: 10, 10, 30


def test_regression_metrics_match_hand_calculation():
    assert regression_metrics(Y, P) == pytest.approx(
        {"MAE": 50 / 3, "MSE": 1100 / 3, "RMSE": math.sqrt(1100 / 3), "R2": 0.945})


def test_subgroups_split_on_the_real_value():
    out = subgroup_metrics(Y, P)
    assert out["all"] == pytest.approx({"n": 3, **regression_metrics(Y, P)})
    assert out["zero"] == pytest.approx({"n": 1, "MAE": 10, "RMSE": 10, "mean_pred": 10})
    assert out["positive"] == pytest.approx(
        {"n": 2, "MAE": 20, "RMSE": math.sqrt(500), "R2": 0.8})


def test_empty_zero_group_gives_blanks_not_a_crash():
    zero = subgroup_metrics([100, 200], [90, 230])["zero"]
    assert zero["n"] == 0
    assert all(math.isnan(zero[k]) for k in ("MAE", "RMSE", "mean_pred"))


def test_fold_summary_uses_sample_standard_deviation():
    sd = math.sqrt(2.5)                       # ddof=1; ddof=0 would give sqrt(2)
    assert fold_summary([20, 21, 22, 23, 24]) == pytest.approx(
        {"mean": 22, "sd": sd, "se": sd / math.sqrt(5)})


def test_fold_summary_needs_two_scores():
    with pytest.raises(ValueError, match="at least 2"):
        fold_summary([20])


def test_time_fit_predict_returns_fitted_model_predictions_and_times():
    X = np.arange(10).reshape(-1, 1)
    model, pred, fit_s, ms_per_1000 = time_fit_predict(
        LinearRegression(), X, 2 * X.ravel(), np.array([[20], [30]]))
    assert pred == pytest.approx([40, 60])
    assert model.predict([[1]]) == pytest.approx([2])
    assert fit_s >= 0 and ms_per_1000 >= 0
