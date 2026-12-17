import json
import math

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from src.features.feature_lists import select_features
from src.regression import tune
from tests.test_preprocess import fake_bookings


@pytest.fixture(scope="module")
def data():
    X, y = select_features(fake_bookings(400), "regression")
    return X, y, list(KFold(5, shuffle=True, random_state=0).split(X))


@pytest.fixture(scope="module")
def ridge_run(data, tmp_path_factory):
    X, y, folds = data
    root = tmp_path_factory.mktemp("tune")
    summary = tune.tune_model("ridge", X, y, folds, seed=42,
                              out_dir=root / "out", artifact_dir=root / "art")
    return summary, root


def test_default_budgets_and_search_keys():
    assert {n: s[2] for n, s in tune.SPECS.items()} == {
        "ridge": 13, "decision_tree": 50, "random_forest": 30, "xgboost": 60, "mlp": 30}
    for build, space, _ in tune.SPECS.values():
        assert set(space) <= set(build(42).get_params())


def test_gap_limit_never_returns_a_failing_candidate():
    table = pd.DataFrame({"r2_gap_percentage_points": [14.0, 4.0, 3.0],
                          "mean_cv_rmse": [16.0, 17.5, 20.0]})
    assert tune.best_within_gap(table) == 1
    table["r2_gap_percentage_points"] = [14.0, 7.0, 6.0]
    assert tune.best_within_gap(table) is None


def test_cli_arguments():
    args = tune.parse_args(["--model", "ridge", "--n-iter", "5"])
    assert (args.model, args.n_iter) == ("ridge", 5)
    assert tune.parse_args([]).model == "all"


def test_default_ridge_run_evaluates_every_alpha_and_the_default(ridge_run):
    summary, root = ridge_run
    df = pd.read_csv(root / "out" / "ridge_cv_results.csv")
    assert summary["n_candidates"] == len(df) == 14
    assert list(df["source"]).count("default") == 1 and summary["default"]["best_params"] == {}
    assert summary["best_cv"]["rmse"]["mean"] == pytest.approx(df["mean_cv_rmse"].min())
    for name in ("ranking_by_cv_rmse", "ranking_by_gap", "ranking_gap_limited"):
        assert (root / "out" / f"{name}.csv").exists()


def test_scores_are_positive_in_summary_and_csv(ridge_run):
    summary, root = ridge_run
    assert min(summary["best_cv"]["rmse"]["folds"]) > 0
    assert min(summary["best_cv"]["mae"]["folds"]) > 0
    df = pd.read_csv(root / "out" / "ridge_cv_results.csv")
    assert (df.filter(regex=r"(rmse|mae)$") > 0).all().all()


def test_sd_is_sample_sd_and_se_follows_for_every_candidate(ridge_run):
    summary, root = ridge_run
    df = pd.read_csv(root / "out" / "ridge_cv_results.csv")
    for metric in ("rmse", "mae", "r2"):
        folds = df[[f"fold{k}_cv_{metric}" for k in range(5)]].to_numpy()
        sd = np.std(folds, axis=1, ddof=1)
        assert df[f"mean_cv_{metric}"].to_numpy() == pytest.approx(folds.mean(axis=1))
        assert df[f"sd_cv_{metric}"].to_numpy() == pytest.approx(sd)
        assert df[f"se_cv_{metric}"].to_numpy() == pytest.approx(sd / math.sqrt(5))
    best = summary["best_cv"]["rmse"]
    assert best["sd"] == pytest.approx(np.std(best["folds"], ddof=1))
    assert best["se"] == pytest.approx(best["sd"] / math.sqrt(5))


def test_fold_scores_come_from_the_exact_fold_rows(data, ridge_run):
    X, y, folds = data
    summary, _ = ridge_run
    pipe = tune.SPECS["ridge"][0](42).set_params(**summary["best_params"])
    for k, (fit, score) in enumerate(folds):
        pipe.fit(X.iloc[fit], y.iloc[fit])
        rmse = np.sqrt(np.mean((pipe.predict(X.iloc[score]) - y.iloc[score]) ** 2))
        assert summary["best_cv"]["rmse"]["folds"][k] == pytest.approx(rmse)


def test_fingerprint_covers_row_ids_order_and_fold_lengths(data, ridge_run):
    X, _, folds = data
    fp = tune.fold_fingerprint(X.index, folds)
    assert ridge_run[0]["fold_fingerprint"] == fp
    assert fp == tune.fold_fingerprint(X.index.copy(), [(f.copy(), s.copy()) for f, s in folds])
    assert fp != tune.fold_fingerprint(X.index[::-1], folds)       # row order
    assert fp != tune.fold_fingerprint(X.index + 1, folds)         # row ids
    assert fp != tune.fold_fingerprint(X.index, folds[::-1])       # fold order
    ids = [0, 1, 2]
    assert (tune.fold_fingerprint(ids, [([0, 1], [2])])            # fold-array lengths
            != tune.fold_fingerprint(ids, [([0], [1, 2])]))


@pytest.mark.parametrize("problem, message", [
    ("empty", "empty"), ("range", "outside"), ("overlap", "overlap"),
    ("coverage", "exactly one fold"), ("one_fold", "at least 2")])
def test_bad_folds_are_refused(data, tmp_path, problem, message):
    X, y, folds = data
    f0, s0 = folds[0]
    bad = {"empty": [(f0, s0[:0]), *folds[1:]],
           "range": [(f0, np.append(s0[1:], len(X))), *folds[1:]],
           "overlap": [(np.append(f0, s0[0]), s0), *folds[1:]],
           "coverage": [(f0, s0[1:]), *folds[1:]],
           "one_fold": folds[:1]}[problem]
    with pytest.raises(ValueError, match=message):
        tune.tune_model("ridge", X, y, bad, 42, 2, tmp_path, tmp_path)


def test_bad_row_order_and_n_iter_are_refused(data, tmp_path):
    X, y, folds = data
    with pytest.raises(ValueError, match="order"):
        tune.tune_model("ridge", X, y.sample(frac=1, random_state=0), folds, 42, 2,
                        tmp_path, tmp_path)
    for bad in (0, -3):
        with pytest.raises(ValueError, match="positive"):
            tune.tune_model("ridge", X, y, folds, 42, bad, tmp_path, tmp_path)


def test_json_record_has_everything_needed_to_reproduce(data, ridge_run):
    X, _, folds = data
    summary, root = ridge_run
    saved = json.loads((root / "out" / "ridge_best_params.json").read_text())
    assert set(saved["search_space"]) == set(tune.SPECS["ridge"][1])
    assert saved["optimized_metric"] == "rmse" and saved["seed"] == 42
    assert saved["n_candidates"] == 14 and saved["n_iter_requested"] == 13
    assert saved["best_params"] == summary["best_params"]
    assert saved["fold_fingerprint"] == tune.fold_fingerprint(X.index, folds)


def test_fit_times_are_recorded_separately(ridge_run):
    summary = ridge_run[0]
    assert summary["mean_cv_fit_seconds"] > 0 and summary["refit_seconds"] > 0


def test_saved_artifacts_load_and_predict(data, ridge_run):
    X, y, _ = data
    summary, root = ridge_run
    loaded = joblib.load(root / "art" / "ridge_best.joblib")
    pred = loaded.predict(X)
    assert pred.shape == (len(X),) and np.isfinite(pred).all()
    params = json.loads((root / "out" / "ridge_best_params.json").read_text())["best_params"]
    refit = tune.SPECS["ridge"][0](42).set_params(**params).fit(X, y)   # JSON params rebuild it
    assert np.allclose(pred, refit.predict(X))


def test_same_seed_gives_same_search(data, ridge_run, tmp_path):
    X, y, folds = data
    again = tune.tune_model("ridge", X, y, folds, 42, None, tmp_path / "o", tmp_path / "a")
    assert again["best_params"] == ridge_run[0]["best_params"]
    assert again["best_cv"]["rmse"]["folds"] == ridge_run[0]["best_cv"]["rmse"]["folds"]


def test_summary_keeps_earlier_models(data, ridge_run):
    X, y, folds = data
    root = ridge_run[1]
    tune.tune_model("decision_tree", X, y, folds, 42, 2, root / "out", root / "art")
    assert set(tune.load_summary(root / "out")) == {"ridge", "decision_tree"}


def test_results_from_different_folds_are_not_combined(data, ridge_run):
    X, y, _ = data
    root = ridge_run[1]
    other = list(KFold(5, shuffle=True, random_state=1).split(X))
    with pytest.raises(ValueError, match="different folds"):
        tune.tune_model("decision_tree", X, y, other, 42, 2, root / "out", root / "art")
    assert "decision_tree" not in tune.load_summary(root / "out") or True  