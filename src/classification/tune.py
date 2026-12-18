import argparse
import json
import math
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from src.classification.baseline import TASK, output_dirs, results_row
from src.classification.data import load_classification_frames
from src.classification.evaluate import (CV_SCORING, METRICS, classification_metrics,
                                         save_confusion_matrix)
from src.classification.models import available_models, get_model
from src.data.eda import CONFIG_PATH, load_config
from src.data.split import cv_folds
from src.features.feature_lists import select_features

TUNING_METRIC = "f1"


def grid_size(space: dict[str, list]) -> int:
    """Number of combinations in the search space."""
    return math.prod(len(values) for values in space.values())


def make_search(module, seed: int, folds: list):
    """GridSearchCV for small spaces, RandomizedSearchCV otherwise (both pick by F1)."""
    common = {"cv": folds, "scoring": CV_SCORING, "refit": TUNING_METRIC, "n_jobs": -1}
    pipe = module.build(seed)
    if grid_size(module.SEARCH_SPACE) <= module.N_ITER:
        return GridSearchCV(pipe, module.SEARCH_SPACE, **common)
    return RandomizedSearchCV(pipe, module.SEARCH_SPACE, n_iter=module.N_ITER,
                              random_state=seed, **common)


def best_fold_scores(search, k: int) -> dict[str, list]:
    """Per-fold scores of the winning setting: {metric: [k scores]}."""
    i = search.best_index_
    return {m: [float(search.cv_results_[f"split{f}_test_{m}"][i]) for f in range(k)]
            for m in METRICS}


def cv_results_table(search) -> pd.DataFrame:
    """Every tried setting with mean/std CV scores, best F1 first.

    Note: the std here is scikit-learn's (ddof=0); the results row uses fold_summary (ddof=1)."""
    res = pd.DataFrame(search.cv_results_)
    params = pd.json_normalize(res["params"]).add_prefix("param_")
    scores = res[[f"{s}_test_{m}" for m in METRICS for s in ("mean", "std")]]
    table = pd.concat([params, scores, res[["rank_test_f1", "mean_fit_time"]]], axis=1)
    return table.sort_values("rank_test_f1").round(4)


def run_tune(name: str, cfg: dict, train: pd.DataFrame, val: pd.DataFrame,
             out_dir: Path, art_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Search on train CV, score the winner on val, save all outputs."""
    seed = cfg["project"]["random_seed"]
    X_tr, y_tr = select_features(train, TASK)
    X_va, y_va = select_features(val, TASK)
    folds = cv_folds(train, cfg)
    module = get_model(name)
    search = make_search(module, seed, folds)

    start = time.perf_counter()
    search.fit(X_tr, y_tr)
    search_seconds = time.perf_counter() - start

    best = search.best_estimator_
    y_pred = best.predict(X_va)
    val_metrics = classification_metrics(y_va, y_pred, best.predict_proba(X_va)[:, 1])
    cv = best_fold_scores(search, len(folds))
    # refit_time_ = seconds of the one refit on full train (same meaning as baseline fit_seconds)
    row = results_row(name, "tuned", "default", cv, val_metrics, search.refit_time_)
    result = pd.DataFrame([row]).round(4)

    is_grid = isinstance(search, GridSearchCV)
    best_info = {
        "model": name,
        "best_params": search.best_params_,
        "best_cv_f1": float(search.best_score_),
        "search_space": module.SEARCH_SPACE,
        "search_type": "grid" if is_grid else "random",
        "n_iter": grid_size(module.SEARCH_SPACE) if is_grid else module.N_ITER,
        "scoring": TUNING_METRIC,
        "cv_folds": len(folds),
        "search_seconds": round(search_seconds, 2),
    }

    folder = out_dir / "tuning"
    folder.mkdir(parents=True, exist_ok=True)
    result.to_csv(folder / f"{name}_results.csv", index=False)
    cv_results_table(search).to_csv(folder / f"{name}_cv_results.csv", index=False)
    (folder / f"{name}_best.json").write_text(json.dumps(best_info, indent=2))
    save_confusion_matrix(y_va, y_pred, f"{name} tuned - validation", folder / f"{name}_cm_val.png")
    art_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, art_dir / f"{name}_tuned.joblib")
    return result, best_info


def main() -> None:
    parser = argparse.ArgumentParser(description="Hyperparameter tuning (train CV, F1)")
    parser.add_argument("--model", required=True, help="model NAME or 'all'")
    args = parser.parse_args()

    cfg = load_config(CONFIG_PATH)
    train, val, _ = load_classification_frames(cfg)
    out_dir, art_dir = output_dirs(cfg)
    names = available_models() if args.model == "all" else [args.model]
    for name in names:
        result, info = run_tune(name, cfg, train, val, out_dir, art_dir)
        cols = ["model", "cv_f1_mean", "cv_f1_sd", "val_f1", "val_roc_auc", "fit_seconds"]
        print(result[cols].to_string(index=False))
        print(f"  {info['search_type']} search, {info['n_iter']} settings x {info['cv_folds']} folds "
              f"in {info['search_seconds']}s | best: {info['best_params']}")
    print(f"Saved to {out_dir / 'tuning'}/ and {art_dir}/")


if __name__ == "__main__":
    main()