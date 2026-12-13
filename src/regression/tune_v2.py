from pathlib import Path

import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import RandomizedSearchCV

from src.data.eda import CONFIG_PATH, load_config
from src.data.split import cv_folds
from src.features.feature_lists import select_features
from src.regression.data import load_regression_frames
from src.regression.models import build_xgboost_v2

OUT_FILE = Path("outputs/regression/tuning_v2/xgboost_v2_cv_results.csv")

SPACE = {
    "model__n_estimators": randint(200, 601),
    "model__learning_rate": loguniform(0.03, 0.2),
    "model__max_depth": randint(4, 11),
    "model__min_child_weight": randint(1, 61),
    "model__reg_lambda": loguniform(1, 30),
    "model__subsample": uniform(0.6, 0.4),          
    "model__colsample_bytree": uniform(0.5, 0.5),   
}


def main() -> None:
    cfg = load_config(CONFIG_PATH)
    seed = cfg["project"]["random_seed"]
    train, _ = load_regression_frames(cfg)          
    X, y = select_features(train, "regression")
    folds = cv_folds(train, cfg)

    search = RandomizedSearchCV(build_xgboost_v2(seed=seed), SPACE, n_iter=30, cv=folds,
                                scoring="neg_root_mean_squared_error", random_state=seed,
                                return_train_score=True, refit=False, error_score="raise")
    r = pd.DataFrame(search.fit(X, y).cv_results_)

    scores = -r[[f"split{k}_test_score" for k in range(len(folds))]]
    r["train_RMSE"] = -r["mean_train_score"]
    r["cv_RMSE"] = scores.mean(axis=1)
    r["cv_se"] = scores.std(axis=1) / len(folds) ** 0.5
    r["gap"] = r["cv_RMSE"] - r["train_RMSE"]

    best = r.loc[r["cv_RMSE"].idxmin()]
    chosen = r[r["cv_RMSE"] <= best["cv_RMSE"] + best["cv_se"]].sort_values("gap").iloc[0]

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT_FILE, index=False)
    for name, row in (("most accurate", best), ("chosen (small gap)", chosen)):
        print(f"{name}: train {row['train_RMSE']:.2f}  CV {row['cv_RMSE']:.2f}  {row['params']}")


if __name__ == "__main__":
    main()