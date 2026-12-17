import math
import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from src.regression.evaluate import (fold_summary, regression_metrics, time_fit_predict,
                                     with_prefix)

Y, P = [0, 100, 200], [10, 90, 230]          # misses: 10, 10, 30


def test_regression_metrics_match_hand_calculation():
    assert regression_metrics(Y, P) == pytest.approx(
        {"MAE": 50 / 3, "MSE": 1100 / 3, "RMSE": math.sqrt(1100 / 3), "R2": 0.945})


def test_errors_are_positive_even_when_predictions_are_too_high():
    m = regression_metrics([100, 100], [130, 110])
    assert m["MAE"] == 20 and m["RMSE"] == pytest.approx(math.sqrt(500))


def test_empty_group_gives_blanks_not_a_crash():
    assert all(math.isnan(v) for v in regression_metrics([], []).values())


def test_with_prefix_names_report_columns():
    assert with_prefix("val", {"RMSE": 1.0, "R2": 0.5}) == {"val_RMSE": 1.0, "val_R2": 0.5}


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
