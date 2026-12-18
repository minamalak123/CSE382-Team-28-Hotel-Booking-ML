"""Temporal stress test: inside the TRAIN split, fit on 2015-2016 arrivals, score 2017 arrivals.

This is a stress test, not an independent forecast: the hyperparameters were tuned by CV over the
whole training split, which includes 2017 bookings. Validation and test are not used.
Run:  python -m src.regression.temporal
"""
import json

import numpy as np
import pandas as pd

from src.data.eda import CONFIG_PATH, load_config
from src.data.split import cv_folds
from src.features.feature_lists import select_features
from src.regression.ablations import OUT_DIR, YEAR_FILE
from src.regression.compare import check_summary
from src.regression.data import load_regression_frames
from src.regression.evaluate import regression_metrics
from src.regression.models import BUILDERS, YEAR, make_pipeline
from src.regression.tune import fold_fingerprint, load_summary

FIT_YEARS, SCORE_YEAR = (2015, 2016), 2017
TEMPORAL_FILE = OUT_DIR / "temporal_year_stress.csv"
NOTE = ("temporal stress test: fit 2015-2016, score 2017 within the training split; "
        "hyperparameters were tuned by CV on the whole training split, 2017 included")


def split_by_year(X, y):
    """(fit part, scoring part) of the training rows, by arrival year."""
    fit = X[YEAR].isin(FIT_YEARS).to_numpy()
    score = (X[YEAR] == SCORE_YEAR).to_numpy()
    if not fit.any() or not score.any():
        raise ValueError("need rows in both the fit years and the scoring year")
    return (X[fit], y[fit]), (X[score], y[score])


def run(name, keep_year, params, seed, fit, score) -> dict:
    """Fit one model on the early years and score the later year (preprocessing refit here)."""
    (X_fit, y_fit), (X_score, y_score) = fit, score
    pred = make_pipeline(name, params, seed, keep_year=keep_year).fit(X_fit, y_fit).predict(X_score)
    naive = np.full(len(y_score), y_fit.mean())               # historical mean ADR
    return {"model": name, "year_in_features": keep_year,
            "fit_years": "-".join(map(str, FIT_YEARS)), "score_year": SCORE_YEAR,
            "n_fit": len(X_fit), "n_score": len(X_score),
            "fit_mean_adr": float(y_fit.mean()), "score_mean_adr": float(y_score.mean()),
            **regression_metrics(y_score, pred),
            "bias": float(np.mean(pred - y_score)),           # < 0: predicts too low
            "naive_RMSE": regression_metrics(y_score, naive)["RMSE"],
            "naive_bias": float(np.mean(naive - y_score)),
            "hyperparameters": json.dumps(params, sort_keys=True, default=str)}


def temporal_rows(summary, fit, score, seed) -> pd.DataFrame:
    rows = []
    for name in BUILDERS:
        for keep in (True, False):
            rows.append(run(name, keep, summary[name]["best_params"], seed, fit, score))
            r = rows[-1]
            print(f"{name:14s} year={keep!s:5s} RMSE {r['RMSE']:.3f}  bias {r['bias']:+.2f}  "
                  f"(naive {r['naive_RMSE']:.3f})")
    return pd.DataFrame(rows)


def add_random_cv(df, ref, fingerprint) -> pd.DataFrame:
    """Random-CV RMSE of the same model and year setting, from the year ablation; blank unless
    the folds and hyperparameters match."""
    df = df.copy()
    df["random_cv_RMSE"] = df["random_cv_RMSE_se"] = np.nan
    if ref is not None:
        ok = ref[ref["fold_fingerprint"] == fingerprint].set_index(["model", "year_in_features"])
        for i, row in df.iterrows():
            key = (row["model"], row["year_in_features"])
            if key in ok.index and (json.loads(ok.loc[key, "hyperparameters"])
                                    == json.loads(row["hyperparameters"])):
                df.loc[i, "random_cv_RMSE"] = ok.loc[key, "cv_RMSE_mean"]
                df.loc[i, "random_cv_RMSE_se"] = ok.loc[key, "cv_RMSE_se"]
    df["temporal_minus_random_cv_RMSE"] = df["RMSE"] - df["random_cv_RMSE"]
    return df


def main() -> None:
    cfg = load_config(CONFIG_PATH)
    train, _ = load_regression_frames(cfg)                # val and test are not used
    X, y = select_features(train, "regression")
    fingerprint = fold_fingerprint(X.index, cv_folds(train, cfg))
    summary = load_summary()
    check_summary(summary, fingerprint)                   # params come from the current tuning
    fit, score = split_by_year(X, y)
    print(f"fit {FIT_YEARS}: {len(fit[0])} rows, score {SCORE_YEAR}: {len(score[0])} rows")

    df = temporal_rows(summary, fit, score, cfg["project"]["random_seed"])
    ref = pd.read_csv(YEAR_FILE) if YEAR_FILE.exists() else None
    df = add_random_cv(df, ref, fingerprint)
    df["fold_fingerprint"], df["note"] = fingerprint, NOTE
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TEMPORAL_FILE, index=False)
    pd.set_option("display.width", 200)
    print(df[["model", "year_in_features", "RMSE", "MAE", "R2", "bias", "naive_RMSE",
              "random_cv_RMSE", "temporal_minus_random_cv_RMSE"]].round(3).to_string(index=False))
    print(f"Saved {TEMPORAL_FILE}")


if __name__ == "__main__":
    main()
