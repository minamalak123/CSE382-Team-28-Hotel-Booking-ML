"""ADR ablations on train CV and validation (the test split is never loaded).

Run:  python -m src.regression.ablations             -> year ablation, all five models
      python -m src.regression.ablations --features  -> XGBoost feature ablation
Every run uses the tuned unrestricted params, the same rows, folds and seed; only the
listed columns change. Results that are identical to earlier runs are reused, not refit.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.eda import CONFIG_PATH, load_config
from src.data.split import cv_folds
from src.features.feature_lists import select_features
from src.regression.compare import MAIN_FILE, check_summary
from src.regression.data import load_regression_frames
from src.regression.evaluate import (cv_columns, cv_scores, fold_summary, regression_metrics,
                                     saved_scores, with_prefix)
from src.regression.models import BUILDERS, YEAR, make_pipeline, strict_drop
from src.regression.tune import fold_fingerprint, load_summary

OUT_DIR = Path("outputs/regression/ablations")
YEAR_FILE = OUT_DIR / "year_ablation.csv"
YEAR_PAIRED_FILE = OUT_DIR / "year_ablation_paired.csv"
FEATURE_FILE = OUT_DIR / "strict_features_ablation.csv"

FEATURE_MODEL = "xgboost"
FEATURE_CONFIGS = {                                  # config name -> columns left out
    "standard": set(),
    "no_special_requests": {"TotalOfSpecialRequests"},
    "strict": strict_drop(),                         # Country and TotalOfSpecialRequests
}


def saved_val(comparison, name, params, fingerprint):
    """Validation metrics of the same tuned model from compare.py, or None if anything differs."""
    if comparison is None:
        return None
    rows = comparison[(comparison["kind"] == "tuned_unrestricted") & (comparison["model"] == name)]
    if len(rows) != 1:
        return None
    r = rows.iloc[0]
    if (r["fold_fingerprint"] != fingerprint
            or json.loads(r["hyperparameters"]) != json.loads(json.dumps(params))):
        return None
    return {m: float(r[f"val_{m}"]) for m in ("MAE", "MSE", "RMSE", "R2")}


def run_config(name, saved, data, seed, drop=(), keep_year=True, val=None) -> dict:
    """CV and validation for one setup. The unchanged setup reuses the tuning CV (and the
    validation scores from compare.py when given); any other setup is computed fresh."""
    X, y, folds, X_val, y_val = data
    pipe = make_pipeline(name, saved["best_params"], seed, keep_year=keep_year, drop=drop)
    unchanged = keep_year and not drop
    cv = saved_scores(saved) if unchanged else cv_scores(pipe, X, y, folds)
    reuse_val = unchanged and val is not None
    if not reuse_val:
        pipe.fit(X, y)                               # whole training split, then validation
        val = regression_metrics(y_val, pipe.predict(X_val))
    return {"model": name, "year_in_features": keep_year,
            "dropped": ", ".join(sorted(drop)) or "none",
            "cv_source": "tuning" if unchanged else "fresh",
            "val_source": "compare" if reuse_val else "fresh",
            "hyperparameters": json.dumps(saved["best_params"], sort_keys=True, default=str),
            **cv_columns(cv), **with_prefix("val", val)}


def difference(row, base) -> dict:
    """row minus base, fold by fold. Positive = `row` has the larger error."""
    folds = [c for c in row.index if c.startswith("cv_rmse_fold")]
    d = row[folds].to_numpy(float) - base[folds].to_numpy(float)
    s = fold_summary(d)
    return {"cv_RMSE_diff_mean": s["mean"], "cv_RMSE_diff_sd": s["sd"], "cv_RMSE_diff_se": s["se"],
            "cv_rmse_diff_folds": json.dumps(d.tolist()), "folds_worse": int((d > 0).sum()),
            **{f"val_{m}_diff": row[f"val_{m}"] - base[f"val_{m}"] for m in ("RMSE", "MAE", "R2")}}


def year_ablation(summary, data, seed, comparison=None, fingerprint=None):
    """Every model with and without ArrivalDateYear; returns (all rows, paired table)."""
    rows = []
    for name in BUILDERS:
        val = saved_val(comparison, name, summary[name]["best_params"], fingerprint)
        for keep in (True, False):
            rows.append(run_config(name, summary[name], data, seed, keep_year=keep,
                                   val=val if keep else None))
            r = rows[-1]
            print(f"{name:14s} year={keep!s:5s} CV RMSE {r['cv_RMSE_mean']:.3f} "
                  f"(SE {r['cv_RMSE_se']:.3f})  val RMSE {r['val_RMSE']:.3f}")
    df = pd.DataFrame(rows)
    paired = []
    for name in BUILDERS:
        w = df[(df["model"] == name) & df["year_in_features"]].iloc[0]
        wo = df[(df["model"] == name) & ~df["year_in_features"]].iloc[0]
        paired.append({"model": name, "cv_RMSE_with": w["cv_RMSE_mean"],
                       "cv_RMSE_without": wo["cv_RMSE_mean"], "val_RMSE_with": w["val_RMSE"],
                       "val_RMSE_without": wo["val_RMSE"], **difference(wo, w)})
    return df, pd.DataFrame(paired)


def feature_ablation(X, y, folds, X_val, y_val, saved, seed, val=None) -> pd.DataFrame:
    """XGBoost with the standard, no-special-requests and strict feature sets (year kept)."""
    data = (X, y, folds, X_val, y_val)
    rows = [{"config": config, **run_config(FEATURE_MODEL, saved, data, seed, drop=drop,
                                            val=val if not drop else None)}
            for config, drop in FEATURE_CONFIGS.items()]
    df = pd.DataFrame(rows)
    base = df.iloc[0]
    diffs = pd.DataFrame([difference(row, base) for _, row in df.iterrows()])
    return pd.concat([df, diffs], axis=1)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="ADR ablation experiments")
    p.add_argument("--features", action="store_true",
                   help="run the XGBoost feature ablation instead of the year ablation")
    args = p.parse_args(argv)

    cfg = load_config(CONFIG_PATH)
    seed = cfg["project"]["random_seed"]
    train, val = load_regression_frames(cfg)                # test is never loaded here
    X, y = select_features(train, "regression")
    X_val, y_val = select_features(val, "regression")
    folds = cv_folds(train, cfg)
    fingerprint = fold_fingerprint(X.index, folds)
    summary = load_summary()
    check_summary(summary, fingerprint)
    comparison = pd.read_csv(MAIN_FILE) if MAIN_FILE.exists() else None
    data = (X, y, folds, X_val, y_val)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    if args.features:
        saved = summary[FEATURE_MODEL]
        df = feature_ablation(*data, saved, seed,
                              saved_val(comparison, FEATURE_MODEL, saved["best_params"], fingerprint))
        df["fold_fingerprint"] = fingerprint
        df.to_csv(FEATURE_FILE, index=False)
        print(df[["config", "dropped", "cv_RMSE_mean", "cv_RMSE_diff_mean", "cv_RMSE_diff_se",
                  "val_RMSE", "val_RMSE_diff"]].round(3).to_string(index=False))
        print(f"Saved {FEATURE_FILE}")
        return

    df, paired = year_ablation(summary, data, seed, comparison, fingerprint)
    df["fold_fingerprint"] = paired["fold_fingerprint"] = fingerprint
    df.to_csv(YEAR_FILE, index=False)
    paired.to_csv(YEAR_PAIRED_FILE, index=False)
    print(paired[["model", "cv_RMSE_with", "cv_RMSE_without", "cv_RMSE_diff_mean",
                  "cv_RMSE_diff_se", "folds_worse", "val_RMSE_with", "val_RMSE_without",
                  "val_RMSE_diff"]].round(3).to_string(index=False))
    print(f"Saved {YEAR_FILE} and {YEAR_PAIRED_FILE}")


if __name__ == "__main__":
    main()
