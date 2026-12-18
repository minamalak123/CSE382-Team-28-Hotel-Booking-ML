import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from src.features.feature_lists import select_features
from src.regression import compare, tune
from tests.test_preprocess import fake_bookings


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    """A real (small) tuning run on fake data, in the format compare.py reads."""
    df = fake_bookings(300)
    X, y = select_features(df.iloc[:240], "regression")
    X_val, y_val = select_features(df.iloc[240:], "regression")
    folds = list(KFold(5, shuffle=True, random_state=0).split(X))
    root = tmp_path_factory.mktemp("tune")
    for name in tune.SPECS:
        tune.tune_model(name, X, y, folds, 42, 2, root / "out", root / "art")
    summary = tune.load_summary(root / "out")
    fp = tune.fold_fingerprint(X.index, folds)
    return X, y, folds, X_val, y_val, summary, fp


@pytest.fixture(scope="module")
def main_table(setup):
    X, y, folds, X_val, y_val, summary, fp = setup
    return compare.evaluate_entries(compare.main_entries(summary, X, y, folds),
                                    X, y, X_val, y_val, 42, fp)


def test_summary_checks(setup):
    summary, fp = setup[5], setup[6]
    compare.check_summary(summary, fp)
    with pytest.raises(SystemExit, match="expected"):
        compare.check_summary({**summary, "xgboost_v2": summary["xgboost"]}, fp)
    old = {**summary, "ridge": {k: v for k, v in summary["ridge"].items() if k != "default"}}
    with pytest.raises(SystemExit, match="old tuning format"):
        compare.check_summary(old, fp)
    with pytest.raises(ValueError, match="different folds"):
        compare.check_summary(summary, "other")


def test_main_table_has_12_rows_and_clear_kinds(main_table):
    table = main_table[0]
    assert len(table) == 12
    assert table["kind"].value_counts().to_dict() == {
        "reference": 2, "default": 5, "tuned_unrestricted": 5}
    assert table.loc[table["kind"] == "reference", "cv_source"].eq("fresh").all()
    assert table.loc[table["kind"] != "reference", "cv_source"].eq("tuning").all()
    assert not [c for c in table.columns if "zero" in c or "positive" in c or "_all_" in c]


def test_saved_cv_is_reused_not_recomputed(setup, main_table):
    summary, table = setup[5], main_table[0].set_index(["kind", "model"])
    for name, rec in summary.items():
        assert table.loc[("tuned_unrestricted", name), "cv_RMSE_mean"] == pytest.approx(
            np.mean(rec["best_cv"]["rmse"]["folds"]))
        assert table.loc[("default", name), "cv_RMSE_mean"] == pytest.approx(
            np.mean(rec["default"]["best_cv"]["rmse"]["folds"]))
        assert table.loc[("default", name), "hyperparameters"] == "{}"


def test_reference_cv_is_fresh_on_the_same_folds(setup, main_table):
    X, y, folds = setup[:3]
    row = main_table[0].set_index("model").loc["mean_predictor"]
    for k, (fit, score) in enumerate(folds):
        rmse = np.sqrt(np.mean((y.iloc[score] - y.iloc[fit].mean()) ** 2))
        assert row[f"cv_rmse_fold{k}"] == pytest.approx(rmse)


def test_train_cv_and_val_metrics_are_separate_and_positive(main_table):
    table = main_table[0]
    for prefix in ("train", "cv", "val"):
        assert {f"{prefix}_RMSE" if prefix != "cv" else "cv_RMSE_mean"} <= set(table.columns)
    errors = table.filter(regex=r"^(train|val)_(MAE|MSE|RMSE)$|^cv_(RMSE|MAE)_mean$")
    assert (errors >= 0).all().all()                  # a full-depth tree can fit train exactly
    assert (table.filter(regex=r"^(val_|cv_)(MAE|RMSE)") > 0).all().all()


def test_identical_configurations_are_fitted_once(setup, monkeypatch):
    X, y, folds, X_val, y_val, summary, fp = setup
    calls = []
    real = compare.time_fit_predict
    monkeypatch.setattr(compare, "time_fit_predict", lambda *a: calls.append(1) or real(*a))
    e = compare.main_entries(summary, X, y, folds)[7]          # tuned ridge
    table, _ = compare.evaluate_entries([e, {**e, "kind": "tuned_gap_limited"}],
                                        X, y, X_val, y_val, 42, fp)
    assert len(calls) == 1 and table["val_RMSE"].nunique() == 1


def test_gap_table_never_shows_a_violating_configuration(setup):
    X, y, folds, X_val, y_val, summary, fp = setup
    summary = json.loads(json.dumps(summary))
    summary["decision_tree"]["best_constrained"] = None       # pretend nothing passed
    ridge = summary["ridge"]                                  # pretend the winner itself passed
    ridge["best_constrained"] = {**{k: ridge[k] for k in ("source", "best_params", "best_cv",
                                                          "mean_cv_fit_seconds")},
                                 "r2_gap_percentage_points": 1.0}
    table, _ = compare.evaluate_entries(compare.gap_entries(summary), X, y, X_val, y_val, 42, fp)
    assert len(table) == 10
    limited = table[table["kind"] == "tuned_gap_limited"].set_index("model")
    assert "no eligible" in limited.loc["decision_tree", "note"]
    assert np.isnan(limited.loc["decision_tree", "val_RMSE"])
    shown = limited[limited["hyperparameters"] != "null"]
    assert "ridge" in shown.index and limited.loc["ridge", "note"] == "same as unrestricted"
    assert (shown["r2_gap_percentage_points"] <= tune.MAX_GAP_POINTS).all()
    assert limited.drop(index=shown.index)["val_RMSE"].isna().all()


def test_one_se_rule_uses_cv_only():
    table = pd.DataFrame({
        "kind": ["tuned_unrestricted"] * 3 + ["default", "tuned_gap_limited"],
        "model": ["a", "b", "c", "d", "e"],
        "cv_RMSE_mean": [10.0, 10.8, 11.5, 5.0, 5.0], "cv_RMSE_se": [1.0, 0.5, 0.5, 0.1, 0.1],
        "cv_fit_seconds": [9.0, 2.0, 1.0, 0.1, 0.1], "val_RMSE": [1.0, 99.0, 99.0, 0.0, 0.0]})
    chosen, pool, cutoff = compare.select_model(table)
    assert (chosen["model"], pool, cutoff) == ("b", ["a", "b"], 11.0)


def test_matched_report_splits_validation_rows():
    y = np.array([100.0, 110.0, 90.0, 80.0])
    preds = {("tuned_unrestricted", "m"): np.array([100.0, 100.0, 100.0, 100.0])}
    out = compare.matched_report(y, preds, np.array([True, True, False, False])).set_index("group")
    assert out["n"].to_dict() == {"matched": 2, "unmatched": 2, "all": 4}
    assert out.loc["matched", "MAE"] == 5 and out.loc["unmatched", "MAE"] == 15


def test_freeze_is_separate_and_write_once(setup, main_table, tmp_path):
    summary, fp = setup[5], setup[6]
    table_file = tmp_path / "comparison_val.csv"
    main_table[0].to_csv(table_file, index=False)
    path = tmp_path / "selection_frozen.json"
    with pytest.raises(SystemExit, match="missing"):
        compare.freeze(summary, fp, 240, path, table_file, needed=[tmp_path / "nope.csv"])
    rec = compare.freeze(summary, fp, 240, path, table_file, needed=[table_file])
    assert rec["selected_model"] in summary and json.loads(path.read_text())["fold_fingerprint"] == fp
    with pytest.raises(FileExistsError):
        compare.freeze(summary, fp, 240, path, table_file, needed=[table_file])


def _rec(rmse, gap, params, lim=None):
    """A tuning-summary record: unrestricted winner + optional gap-limited (best_constrained)."""
    cv = {m: {"mean": v, "se": 0.1} for m, v in (("rmse", rmse), ("mae", rmse / 2), ("r2", 0.8))}
    return {"best_params": params, "best_cv": cv, "r2_gap_percentage_points": gap,
            "best_constrained": lim}


GAP_SUMMARY = {   # unrestricted 'a' is best overall, but only b and c have gap-limited candidates
    "a": _rec(10.0, 12.0, {"p": "a"}),
    "b": _rec(12.0, 9.0, {"p": "b"}, lim=_rec(15.0, 4.0, {"p": "b_lim"})),
    "c": _rec(11.0, 8.0, {"p": "c"}, lim=_rec(14.0, 4.9, {"p": "c_lim"})),
}


def test_gap_rule_uses_constrained_cv_only():
    assert compare.select_gap_model(GAP_SUMMARY) == "c"              # 14.0 < 15.0; 'a' ignored
    lim = GAP_SUMMARY[compare.select_gap_model(GAP_SUMMARY)]["best_constrained"]
    assert lim["r2_gap_percentage_points"] <= tune.MAX_GAP_POINTS


def test_gap_rule_skips_violating_or_missing_candidates():
    bad = {**GAP_SUMMARY, "c": _rec(11.0, 8.0, {"p": "c"}, lim=_rec(1.0, 6.0, {"p": "c_lim"}))}
    assert compare.select_gap_model(bad) == "b"                      # c's gap 6 > 5
    with pytest.raises(SystemExit, match="no model"):
        compare.select_gap_model({"a": GAP_SUMMARY["a"]})


def test_gap_freeze_is_write_once_and_leaves_the_main_freeze_alone(tmp_path):
    main = tmp_path / "selection_frozen.json"
    main.write_text('{"selected_model": "xgboost"}')
    before = main.read_bytes()
    path = tmp_path / "selection_gap_frozen.json"
    rec = compare.freeze_gap(GAP_SUMMARY, "fp", 240, path)
    saved = json.loads(path.read_text())
    assert saved == rec and rec["selected_model"] == "c" and rec["best_params"] == {"p": "c_lim"}
    assert (rec["max_gap_points"], rec["r2_gap_percentage_points"], rec["cv_RMSE_mean"]) == (5.0, 4.9, 14.0)
    assert {"rule", "cv_RMSE_se", "cv_R2_mean", "cv_R2_se", "setup", "fold_fingerprint",
            "n_train_rows", "frozen_at"} <= set(rec)
    with pytest.raises(FileExistsError):
        compare.freeze_gap(GAP_SUMMARY, "fp", 240, path)
    assert main.read_bytes() == before


def test_no_obsolete_names_in_the_updated_modules():
    for f in ("models", "tune", "evaluate", "compare", "diagnostics"):
        text = Path(f"src/regression/{f}.py").read_text(encoding="utf-8")
        assert "xgboost_v2" not in text and "subgroup" not in text and "zero_adr" not in text
