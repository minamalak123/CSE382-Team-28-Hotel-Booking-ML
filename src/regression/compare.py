
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_validate

from src.data.eda import CONFIG_PATH, load_config
from src.data.split import cv_folds
from src.features.feature_lists import select_features
from src.features.preprocess import make_model_pipeline
from src.regression.ablations import _flat, make_pipeline
from src.regression.data import load_regression_frames
from src.regression.diagnostics import matched_mask
from src.regression.evaluate import (fold_summary, regression_metrics, subgroup_metrics,
                                     time_fit_predict)
from src.regression.tune import SCORING, SPECS, fold_fingerprint, load_summary, MAX_GAP

OUT_DIR = Path("outputs/regression")
DIAG_DIR = OUT_DIR / "diagnostics"
FREEZE_FILE = OUT_DIR / "selection_frozen.json"
NEEDED_BEFORE_FREEZE = [OUT_DIR / "ablations" / f for f in (
    "indirect_leakage_ablation.csv", "adr_zero_ablation.csv",
    "ablation_year_paired.csv", "temporal_year_stress.csv")]
RULE = ("among tuned models with train-CV R2 gap <= 5 points, one-standard-error rule on CV RMSE: "
        "keep every model within one SE of the best, then take the lowest mean CV fit time")

def _cv_stats(rmse, mae, r2, fit_seconds) -> dict:
    out = {"cv_fit_seconds": float(fit_seconds)}
    for name, scores in (("RMSE", rmse), ("MAE", mae), ("R2", r2)):
        out.update({f"cv_{name}_{k}": v for k, v in fold_summary(scores).items()})
    return out


def _cv_fresh(pipe, X, y, folds) -> dict:
    r = cross_validate(pipe, X, y, cv=folds, scoring=SCORING, error_score="raise")
    return _cv_stats(-r["test_rmse"], -r["test_mae"], r["test_r2"], r["fit_time"].mean())


def _cv_tuned(saved) -> dict:
    f = {m: saved["best_cv"][m]["folds"] for m in ("rmse", "mae", "r2")}   # already positive
    out = _cv_stats(f["rmse"], f["mae"], f["r2"], saved["mean_cv_fit_seconds"])
    out["cv_gap_pts"] = saved["gap_r2_pts"]
    return out


def _val_columns(pipe, X, y, X_val, y_val):
    pipe, pred, fit_s, pred_ms = time_fit_predict(pipe, X, y, X_val)
    cols = {"train_RMSE": regression_metrics(y, pipe.predict(X))["RMSE"],
            "refit_seconds": fit_s, "predict_ms_per_1000": pred_ms}
    cols.update({f"val_{k}": v for k, v in _flat(subgroup_metrics(y_val, pred)).items()})
    return cols, pred


def build_comparison(X, y, folds, X_val, y_val, summary, seed, fingerprint):
    """10 rows: 2 references, 4 default-setting baselines, 4 tuned models."""
    specs = [("reference", "mean_predictor", make_model_pipeline("regression", DummyRegressor()), {}),
             ("reference", "linear_regression",
              make_model_pipeline("regression", LinearRegression()), {})]
    specs += [("baseline", n, SPECS[n][0](seed), {}) for n in SPECS]
    specs += [("tuned", n, make_pipeline(n, summary[n]["best_params"], seed, True),
               summary[n]["best_params"]) for n in SPECS]
    rows, preds = [], {}
    for kind, name, pipe, params in specs:
        cv = _cv_tuned(summary[name]) if kind == "tuned" else _cv_fresh(pipe, X, y, folds)
        val, preds[(kind, name)] = _val_columns(pipe, X, y, X_val, y_val)
        rows.append({"kind": kind, "model": name, "parameters": json.dumps(params, default=str),
                     **cv, **val, "fold_fingerprint": fingerprint})
        print(f"{kind:9s} {name:18s} CV RMSE {cv['cv_RMSE_mean']:.3f}  "
              f"val RMSE {val['val_all_RMSE']:.3f}")
    return pd.DataFrame(rows), preds


def matched_report(y_val, preds, matched) -> pd.DataFrame:
    """Val metrics for rows with and without a train row sharing every feature."""
    rows = []
    for (kind, name), pred in preds.items():
        for group, m in (("matched", matched), ("unmatched", ~matched)):
            rows.append({"kind": kind, "model": name, "group": group,
                         **_flat(subgroup_metrics(y_val[m], pred[m]))})
    return pd.DataFrame(rows)


def select_model(table):
    """Gap filter, then one-SE rule on tuned CV RMSE. Returns the chosen row and the models within one SE."""
    tuned = table[(table["kind"] == "tuned") & (table["cv_gap_pts"] <= 100 * MAX_GAP)]
    best = tuned.loc[tuned["cv_RMSE_mean"].idxmin()]
    pool = tuned[tuned["cv_RMSE_mean"] <= best["cv_RMSE_mean"] + best["cv_RMSE_se"]]
    return pool.loc[pool["cv_fit_seconds"].idxmin()], pool["model"].tolist()

def freeze(table, summary, fingerprint, path=FREEZE_FILE, needed=NEEDED_BEFORE_FREEZE) -> dict:
    missing = [str(p) for p in needed if not Path(p).exists()]
    if missing:
        raise SystemExit(f"run the ablations and the temporal test before freezing; missing: {missing}")
    if path.exists():
        raise FileExistsError(f"{path} already exists; the freeze is write-once (delete it by hand "
                              "only if the selection is deliberately being redone)")
    chosen, pool = select_model(table)
    record = {"selected_model": chosen["model"],
              "best_params": summary[chosen["model"]]["best_params"],
              "setup": {"zero_adr_in_training": True, "year_in_features": True},
              "rule": RULE, "models_within_one_se": pool,
              "cv_RMSE_mean": float(chosen["cv_RMSE_mean"]), "cv_RMSE_se": float(chosen["cv_RMSE_se"]),
              "fold_fingerprint": fingerprint,
              "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path.write_text(json.dumps(record, indent=2, default=str))
    return record


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Compare the ADR regression models")
    p.add_argument("--freeze", action="store_true", help="also write selection_frozen.json")
    args = p.parse_args(argv)

    cfg = load_config(CONFIG_PATH)
    train, val = load_regression_frames(cfg)                # test is never loaded here
    X, y = select_features(train, "regression")
    X_val, y_val = select_features(val, "regression")
    folds = cv_folds(train, cfg)
    fingerprint = fold_fingerprint(X.index, folds)

    summary = load_summary()
    for m in SPECS:
        if m not in summary:
            raise SystemExit(f"no tuning result for {m}: run python -m src.regression.tune first")
        if summary[m]["fold_fingerprint"] != fingerprint:
            raise ValueError(f"{m}: tuning used different folds or rows; re-run tune.py")

    table, preds = build_comparison(X, y, folds, X_val, y_val, summary,
                                    cfg["project"]["random_seed"], fingerprint)
    report = matched_report(y_val, preds, matched_mask(train, val).to_numpy())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "comparison_val.csv", index=False)
    report.to_csv(DIAG_DIR / "val_matched_vs_unmatched.csv", index=False)
    chosen, pool = select_model(table)
    print(f"One-SE rule would pick: {chosen['model']} (within one SE: {pool})")
    if args.freeze:
        freeze(table, summary, fingerprint)
        print(f"Frozen -> {FREEZE_FILE}")


if __name__ == "__main__":
    main()