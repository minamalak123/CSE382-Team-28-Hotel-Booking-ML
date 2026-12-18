"""
Tests for src/classification/ablations.py on fake data (no real data needed).

Complexity: KNN on ~400 fake rows, 4 feature sets x 5 folds; runs in a few seconds.
"""
import json

import numpy as np
import pytest

from src.classification import ablations
from src.features.feature_lists import add_engineered_features
from tests.fakes import fake_raw_bookings

CFG = {"project": {"random_seed": 42}, "validation": {"cross_validation_folds": 5}}
KNN_BEST = {"model__n_neighbors": 7, "model__weights": "distance", "model__p": 1}


@pytest.fixture
def train():
    return add_engineered_features(fake_raw_bookings(n_unique=200, seed=0))


@pytest.fixture
def results_dir(tmp_path):
    (tmp_path / "tuning").mkdir()
    (tmp_path / "tuning" / "knn_best.json").write_text(json.dumps({"best_params": KNN_BEST}))
    return tmp_path


def test_no_deposit_removes_only_deposit_type():
    default = ablations.raw_columns(ablations.build_variant("knn", "default", 42, KNN_BEST))
    no_dep = ablations.raw_columns(ablations.build_variant("knn", "no_deposit", 42, KNN_BEST))
    assert "DepositType" in default and "DepositType" not in no_dep
    assert set(default) - set(no_dep) == {"DepositType"}


def test_strict_removes_the_two_uncertain_columns():
    default = ablations.raw_columns(ablations.build_variant("knn", "default", 42, KNN_BEST))
    strict = ablations.raw_columns(ablations.build_variant("knn", "strict", 42, KNN_BEST))
    assert set(default) - set(strict) == {"Country", "TotalOfSpecialRequests"}


def test_strict_no_deposit_removes_all_three_columns():
    default = ablations.raw_columns(ablations.build_variant("knn", "default", 42, KNN_BEST))
    both = ablations.raw_columns(ablations.build_variant("knn", "strict_no_deposit", 42, KNN_BEST))
    assert set(default) - set(both) == {"Country", "TotalOfSpecialRequests", "DepositType"}
    assert len(both) == 24


def test_best_params_are_applied():
    pipe = ablations.build_variant("knn", "strict", 42, KNN_BEST)
    assert pipe.get_params()["model__n_neighbors"] == 7


def test_removing_an_unused_column_fails():
    pipe = ablations.build_variant("knn", "no_deposit", 42, KNN_BEST)
    with pytest.raises(ValueError, match="not used"):
        ablations.without_column(pipe, "DepositType")


def test_unknown_feature_set_fails():
    with pytest.raises(ValueError, match="Unknown feature set"):
        ablations.build_variant("knn", "no_country", 42, KNN_BEST)


def test_paired_delta():
    d = ablations.paired_delta([0.70, 0.72, 0.74], [0.75, 0.75, 0.75])
    assert d["mean"] == pytest.approx(-0.03)
    assert d["sd"] == pytest.approx(np.std([-0.05, -0.03, -0.01], ddof=1))
    assert ablations.paired_delta([0.7, 0.8], [0.7, 0.8]) == {"mean": 0.0, "sd": 0.0}


def test_missing_best_json_fails(tmp_path):
    with pytest.raises(FileNotFoundError, match="tune"):
        ablations.load_best_params("knn", tmp_path)


def test_run_end_to_end_on_fake_data(train, results_dir):
    table = ablations.run(["knn"], CFG, train, results_dir)
    assert list(table["feature_set"]) == ["default", "strict", "no_deposit", "strict_no_deposit"]
    assert list(table["n_raw_features"]) == [27, 25, 26, 24]
    assert table.loc[0, "cv_f1_delta_mean"] == 0.0
    assert (results_dir / "ablations" / "ablation_results.csv").exists()
    assert (results_dir / "ablations" / "ablation_f1_delta.png").stat().st_size > 0
    assert not any(c.startswith(("val_", "test_")) for c in table.columns)


def test_tuning_check_reports_both_values(train, results_dir):
    table = ablations.run(["knn"], CFG, train, results_dir)
    row = table.iloc[[0]].assign(cv_f1_mean=0.75)
    (results_dir / "tuning" / "knn_results.csv").write_text("cv_f1_mean\n0.7508\n")
    check = ablations.tuning_check(row, results_dir)
    assert check.loc[0, "abs_diff"] == pytest.approx(0.0008)
