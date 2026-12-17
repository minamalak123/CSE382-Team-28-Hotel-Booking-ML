from pathlib import Path

import pandas as pd
from sklearn.base import clone

from src.data.eda import CONFIG_PATH, load_config
from src.evaluation.dimred_experiment import plot_variance, run_one
from src.features.dim_reduction import (components_for, explained_variance_table,
                                        make_reduced_pipeline)
from src.features.feature_lists import select_features
from src.regression.data import load_regression_frames
from src.regression.models import BUILDERS, REFERENCES
from src.regression.tune import load_summary

OUT = Path("outputs/regression/pca")


def models(tuning, seed):
    """name -> (model, tuned settings)."""
    return {"linear_regression": (REFERENCES["linear_regression"]()["model"], {}),
            "ridge_tuned": (BUILDERS["ridge"](seed)["model"], tuning["ridge"]["best_params"]),
            "xgboost_tuned": (BUILDERS["xgboost"](seed)["model"], tuning["xgboost"]["best_params"])}


def run(train, val, tuning, seed, out_dir=OUT):
    X_tr, y_tr = select_features(train, "regression")
    X_va, y_va = select_features(val, "regression")
    out_dir.mkdir(parents=True, exist_ok=True)

    table = explained_variance_table("regression", X_tr, seed)      
    k90, k95 = components_for(table, 0.90), components_for(table, 0.95)
    table.round(6).to_csv(out_dir / "pca_variance.csv", index=False)
    plot_variance(table, k90, k95, out_dir / "pca_variance.png")

    rows = []
    for name, (model, settings) in models(tuning, seed).items():
        for kind in ("none", "pca"):
            pipe = make_reduced_pipeline("regression", clone(model), kind, seed).set_params(**settings)
            rows.append(run_one("regression", name, pipe, X_tr, y_tr, X_va, y_va, kind))
    res = pd.DataFrame(rows).round(4)
    res.to_csv(out_dir / "pca_comparison.csv", index=False)
    return res


def main():
    cfg = load_config(CONFIG_PATH)
    train, val = load_regression_frames(cfg)                # the test split is never loaded
    res = run(train, val, load_summary(), cfg["project"]["random_seed"])
    print(res.to_string(index=False))
    print(f"Saved to {OUT}/")


if __name__ == "__main__":
    main()
