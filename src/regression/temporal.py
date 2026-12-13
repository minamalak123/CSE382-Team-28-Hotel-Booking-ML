
import numpy as np
import pandas as pd

from src.data.eda import CONFIG_PATH, load_config
from src.features.feature_lists import select_features
from src.regression.ablations import OUT_DIR, YEAR, _flat, make_pipeline
from src.regression.data import load_regression_frames
from src.regression.evaluate import subgroup_metrics
from src.regression.tune import SPECS, load_summary

FIT_YEARS, SCORE_YEAR = (2015, 2016), 2017
CONFIGS = [(m, y) for m in SPECS for y in ((True,) if m == "ridge" else (True, False))]


def split_by_year(X, y):
    fit = X[YEAR].isin(FIT_YEARS).to_numpy()
    score = (X[YEAR] == SCORE_YEAR).to_numpy()
    if not fit.any() or not score.any():
        raise ValueError("need rows in both the fit years and the scoring year")
    return (X[fit], y[fit]), (X[score], y[score])


def run(name, year, params, seed, fit, score) -> dict:
    (X_fit, y_fit), (X_score, y_score) = fit, score
    pipe = make_pipeline(name, params, seed, year).fit(X_fit, y_fit)   # preprocessing refit here
    pred = pipe.predict(X_score)
    return {"model": name, "year_in_features": year,
            "fit_years": "-".join(map(str, FIT_YEARS)), "score_year": SCORE_YEAR,
            "n_fit": len(X_fit), "n_score": len(X_score),
            "fit_mean_adr": float(y_fit.mean()), "score_mean_adr": float(y_score.mean()),
            "bias": float(np.mean(pred - y_score)),                    # prediction minus actual
            "naive_RMSE": float(np.sqrt(np.mean((y_score - y_fit.mean()) ** 2))),
            **_flat(subgroup_metrics(y_score, pred))}


def main() -> None:
    cfg = load_config(CONFIG_PATH)
    seed = cfg["project"]["random_seed"]
    train, _ = load_regression_frames(cfg)                # val and test are not used
    fit, score = split_by_year(*select_features(train, "regression"))
    summary = load_summary()
    rows = []
    for name, year in CONFIGS:
        rows.append(run(name, year, summary[name]["best_params"], seed, fit, score))
        r = rows[-1]
        print(f"{name:14s} year={year!s:5s} RMSE {r['all_RMSE']:.3f}  bias {r['bias']:+.2f}  "
              f"(naive {r['naive_RMSE']:.3f})")
    df = pd.DataFrame(rows)

    ref_file = OUT_DIR / "indirect_leakage_ablation.csv"
    if ref_file.exists():                                 # the same setup under random CV
        ref = pd.read_csv(ref_file).query("zero_adr_in_training")
        ref = ref[["model", "year_in_features", "cv_all_RMSE_mean"]].rename(
            columns={"cv_all_RMSE_mean": "random_cv_RMSE"})
        df = df.merge(ref, on=["model", "year_in_features"], how="left")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "temporal_year_stress.csv", index=False)
    print(f"Saved {OUT_DIR / 'temporal_year_stress.csv'}")


if __name__ == "__main__":
    main()