import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from src.features.feature_lists import select_features
from src.regression import ablations, tune
from src.regression.models import make_pipeline
from tests.test_preprocess import fake_bookings


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    """A small real tuning run on fake data, in the format the ablations read."""
    df = fake_bookings(300)
    X, y = select_features(df.iloc[:240], "regression")
    X_val, y_val = select_features(df.iloc[240:], "regression")
    folds = list(KFold(5, shuffle=True, random_state=0).split(X))
    root = tmp_path_factory.mktemp("tune")
    for name in tune.SPECS:
        tune.tune_model(name, X, y, folds, 42, 2, root / "out", root / "art")
    return (X, y, folds, X_val, y_val), tune.load_summary(root / "out"), tune.fold_fingerprint(X.index, folds)


@pytest.fixture(scope="module")
def result(setup):
    data, summary, fp = setup
    return ablations.year_ablation(summary, data, 42, None, fp)


def test_every_model_with_and_without_the_year(result):
    df, paired = result
    assert len(df) == 10 and paired["model"].tolist() == list(tune.SPECS)
    for name in tune.SPECS:
        assert sorted(df.loc[df["model"] == name, "year_in_features"]) == [False, True]
    assert (df["dropped"] == "none").all()                    # nothing else is removed


def test_with_year_reuses_tuning_cv_and_without_is_fresh(setup, result):
    summary, df = setup[1], result[0]
    for name, rec in summary.items():
        w = df[(df["model"] == name) & df["year_in_features"]].iloc[0]
        assert w["cv_source"] == "tuning"
        assert [w[f"cv_rmse_fold{k}"] for k in range(5)] == rec["best_cv"]["rmse"]["folds"]
    assert df.loc[~df["year_in_features"], "cv_source"].eq("fresh").all()


def test_without_year_cv_matches_fitting_each_fold_by_hand(setup, result):
    (X, y, folds, _, _), summary, _ = setup
    row = result[0].query("model == 'ridge' and not year_in_features").iloc[0]
    pipe = make_pipeline("ridge", summary["ridge"]["best_params"], 42, keep_year=False)
    for k, (fit, score) in enumerate(folds):
        pred = pipe.fit(X.iloc[fit], y.iloc[fit]).predict(X.iloc[score])
        assert row[f"cv_rmse_fold{k}"] == pytest.approx(np.sqrt(np.mean((pred - y.iloc[score]) ** 2)))


def test_paired_difference_is_without_minus_with(result):
    df, paired = result
    for _, p in paired.iterrows():
        w = df[(df["model"] == p["model"]) & df["year_in_features"]].iloc[0]
        wo = df[(df["model"] == p["model"]) & ~df["year_in_features"]].iloc[0]
        d = np.array([wo[f"cv_rmse_fold{k}"] - w[f"cv_rmse_fold{k}"] for k in range(5)])
        assert p["cv_RMSE_diff_mean"] == pytest.approx(d.mean())
        assert p["cv_RMSE_diff_sd"] == pytest.approx(d.std(ddof=1))
        assert p["cv_RMSE_diff_se"] == pytest.approx(d.std(ddof=1) / 5 ** 0.5)
        assert json.loads(p["cv_rmse_diff_folds"]) == pytest.approx(d.tolist())
        assert p["folds_worse"] == int((d > 0).sum())
        assert p["val_RMSE_diff"] == pytest.approx(wo["val_RMSE"] - w["val_RMSE"])


def _comparison(summary, fp, model="ridge"):
    return pd.DataFrame([{"kind": "tuned_unrestricted", "model": model, "fold_fingerprint": fp,
                          "hyperparameters": json.dumps(summary[model]["best_params"], sort_keys=True),
                          "val_MAE": 1.0, "val_MSE": 4.0, "val_RMSE": 2.0, "val_R2": 0.5}])


def test_with_year_validation_is_reused_only_when_everything_matches(setup):
    data, summary, fp = setup
    comp = _comparison(summary, fp)
    assert ablations.saved_val(comp, "ridge", summary["ridge"]["best_params"], fp) == {
        "MAE": 1.0, "MSE": 4.0, "RMSE": 2.0, "R2": 0.5}
    assert ablations.saved_val(comp, "ridge", summary["ridge"]["best_params"], "other") is None
    assert ablations.saved_val(comp, "ridge", {"model__alpha": 123.0}, fp) is None
    assert ablations.saved_val(comp, "mlp", summary["mlp"]["best_params"], fp) is None
    assert ablations.saved_val(None, "ridge", summary["ridge"]["best_params"], fp) is None
    val = ablations.saved_val(comp, "ridge", summary["ridge"]["best_params"], fp)
    w = ablations.run_config("ridge", summary["ridge"], data, 42, keep_year=True, val=val)
    wo = ablations.run_config("ridge", summary["ridge"], data, 42, keep_year=False, val=val)
    assert (w["val_source"], w["val_RMSE"]) == ("compare", 2.0)
    assert wo["val_source"] == "fresh" and wo["val_RMSE"] != 2.0


def test_no_obsolete_zero_adr_or_v2_logic():
    text = Path("src/regression/ablations.py").read_text(encoding="utf-8")
    assert "xgboost_v2" not in text and "zero" not in text.lower() and "subgroup" not in text
