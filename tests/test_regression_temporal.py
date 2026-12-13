import numpy as np
import pytest

from src.features.feature_lists import select_features
from src.regression import temporal
from src.regression.ablations import YEAR
from tests.test_preprocess import fake_bookings


@pytest.fixture(scope="module")
def parts():
    return temporal.split_by_year(*select_features(fake_bookings(300), "regression"))


def test_fit_years_are_strictly_earlier_than_the_scoring_year(parts):
    (X_fit, _), (X_score, _) = parts
    assert set(X_fit[YEAR]) <= {2015, 2016} and set(X_score[YEAR]) == {2017}
    assert len(X_fit) + len(X_score) == 300


@pytest.mark.parametrize("year", [True, False])
def test_run_reports_bias_and_naive_baseline(year, parts):
    row = temporal.run("decision_tree", year, {"model__max_depth": 3}, 42, *parts)
    assert row["year_in_features"] == year and row["n_score"] == len(parts[1][0])
    assert np.isfinite([row["all_RMSE"], row["bias"], row["naive_RMSE"]]).all()
    assert row["naive_RMSE"] > 0