import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.eda import CONFIG_PATH, load_config
from src.data.split import cv_folds
from src.features.feature_lists import select_features
from src.regression.data import load_regression_frames
from src.regression.evaluate import fold_summary, subgroup_metrics
from src.regression.tune import SPECS, fold_fingerprint, load_summary

OUT_DIR = Path("outputs/regression/ablations")
YEAR = "ArrivalDateYear"
# (model, zero rows kept in training, year kept in features): 2 for ridge + 4 for each tree model = 14
CONFIGS = [(m, zeros, year) for m in SPECS for zeros in (True, False)
           for year in ((True,) if m == "ridge" else (True, False))]
COMPARE = ["cv_all_RMSE_mean", "cv_positive_RMSE_mean", "cv_zero_MAE_mean",
           "cv_zero_mean_pred_mean", "val_all_RMSE"]


def make_pipeline(name, params, seed, keep_year):
    pipe = SPECS[name][0](seed).set_params(**params)
    if not keep_year:
        # Columns that no transformer lists are dropped, so this edits only the feature list.
        # The raw column stays in X (ArrivalDayOfWeek is already built from it).
        pipe.set_params(prep__transformers=[
            (n, t, [c for c in cols if c != YEAR]) for n, t, cols in pipe["prep"].transformers])
    return pipe


def _flat(metrics) -> dict:
    return {f"{group}_{k}": v for group, d in metrics.items() for k, v in d.items()}


def _fit_score(pipe, X_fit, y_fit, X_score, y_score, keep_zeros):
    """Zero rows are removed from the fitting part only; the scoring part is never touched."""
    if not keep_zeros:
        keep = (y_fit != 0).to_numpy()
        X_fit, y_fit = X_fit[keep], y_fit[keep]
    pipe.fit(X_fit, y_fit)                                  # preprocessing is refit here
    return len(y_fit), _flat(subgroup_metrics(y_score, pipe.predict(X_score)))


def run_config(name, zeros, year, saved, seed, data) -> dict:
    X, y, folds, X_val, y_val = data
    params = saved["best_params"]
    cv, n_fit = [], []
    for fit, score in folds:
        n, m = _fit_score(make_pipeline(name, params, seed, year),
                          X.iloc[fit], y.iloc[fit], X.iloc[score], y.iloc[score], zeros)
        cv.append(m)
        n_fit.append(n)
    cv = pd.DataFrame(cv)
    n_final, val = _fit_score(make_pipeline(name, params, seed, year), X, y, X_val, y_val, zeros)

    row = {"model": name, "zero_adr_in_training": zeros, "year_in_features": year,
           "n_train": len(X), "n_val": len(X_val), "n_fit_final": n_final,
           "n_fit_per_fold": json.dumps(n_fit), "cv_zero_rows_scored": int(cv["zero_n"].sum()),
           "hyperparameters": json.dumps(params, default=str),
           "fold_fingerprint": saved["fold_fingerprint"]}
    for col in cv.columns:
        if not col.endswith("_n"):
            row.update({f"cv_{col}_{k}": v for k, v in fold_summary(cv[col]).items()})
    row.update({f"cv_rmse_fold{k}": v for k, v in enumerate(cv["all_RMSE"])})
    row.update({f"val_{k}": v for k, v in val.items()})
    if zeros and year:     
        tuned = np.asarray(saved["best_cv"]["rmse"]["folds"])
        row["tuning_rmse_max_abs_diff"] = float(np.abs(cv["all_RMSE"].to_numpy() - tuned).max())
    return row


def _paired(df, vary, on) -> pd.DataFrame:
    """Rows that differ only in `vary`. Differences are 'without' minus 'with', so a positive
    RMSE difference means removing it made the model worse. Descriptive: 5 folds, not a test."""
    fold_cols = [c for c in df.columns if c.startswith("cv_rmse_fold")]
    w, wo = df[df[vary]].set_index(on), df[~df[vary]].set_index(on)
    rows = []
    for key in w.index.intersection(wo.index):
        a, b = w.loc[key], wo.loc[key]
        d = b[fold_cols].to_numpy(float) - a[fold_cols].to_numpy(float)
        s = fold_summary(d)
        rec = dict(zip(on, key))
        for m in COMPARE:
            rec[f"{m}_with"], rec[f"{m}_without"] = a[m], b[m]
        rec.update({"rmse_diff_mean": s["mean"], "rmse_diff_sd": s["sd"], "rmse_diff_se": s["se"],
                    "rmse_diff_folds": json.dumps(d.tolist()),
                    "fold_fingerprint": a["fold_fingerprint"]})
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config(CONFIG_PATH)
    seed = cfg["project"]["random_seed"]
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

    data = (X, y, folds, X_val, y_val)
    rows = []
    for name, zeros, year in CONFIGS:
        rows.append(run_config(name, zeros, year, summary[name], seed, data))
        r = rows[-1]
        print(f"{name:14s} zeros={zeros!s:5s} year={year!s:5s} "
              f"CV RMSE {r['cv_all_RMSE_mean']:.3f} (SE {r['cv_all_RMSE_se']:.3f})  "
              f"val RMSE {r['val_all_RMSE']:.3f}")

    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "indirect_leakage_ablation.csv", index=False)
    _paired(df, "zero_adr_in_training", ["model", "year_in_features"]).to_csv(
        OUT_DIR / "adr_zero_ablation.csv", index=False)
    _paired(df, "year_in_features", ["model", "zero_adr_in_training"]).to_csv(
        OUT_DIR / "ablation_year_paired.csv", index=False)
    print(f"Saved 3 CSVs to {OUT_DIR}/")


if __name__ == "__main__":
    main()