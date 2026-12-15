import argparse
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import RandomizedSearchCV
from src.data.eda import CONFIG_PATH, load_config
from src.data.split import cv_folds
from src.features.feature_lists import select_features
from src.regression.data import load_regression_frames
from src.regression.evaluate import fold_summary
from src.regression.models import (build_decision_tree, build_mlp, build_random_forest,
                                   build_ridge, build_xgboost, build_xgboost_v2)

OUT_DIR = Path("outputs/regression/tuning")
ARTIFACT_DIR = Path("artifacts/regression")
SUMMARY_FILE = "tuning_summary.json"

SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}

SPECS = {
    "ridge": (lambda seed: build_ridge(),
              {"model__alpha": np.logspace(-3, 3, 13).tolist()}, 13),   # 13 values, all tried
    "decision_tree": (lambda seed: build_decision_tree(seed=seed),
                      {"model__max_depth": randint(4, 31),
                       "model__min_samples_split": randint(2, 61),
                       "model__min_samples_leaf": randint(1, 51)}, 30),
    "random_forest": (lambda seed: build_random_forest(seed=seed),
                      {"model__n_estimators": randint(100, 301),
                       "model__max_depth": [None, *range(10, 41)],
                       "model__min_samples_leaf": randint(1, 11),
                       "model__max_features": uniform(0.2, 0.8)}, 15),
    "xgboost": (lambda seed: build_xgboost(seed=seed),
                {"model__n_estimators": randint(100, 801),
                 "model__learning_rate": loguniform(0.02, 0.3),
                 "model__max_depth": randint(3, 11),
                 "model__subsample": uniform(0.6, 0.4),
                 "model__colsample_bytree": uniform(0.5, 0.5)}, 15),
    "xgboost_v2": (lambda seed: build_xgboost_v2(seed=seed),
                   {"model__n_estimators": randint(300, 1201),
                    "model__learning_rate": loguniform(0.02, 0.15),
                    "model__max_depth": randint(3, 7),
                    "model__min_child_weight": loguniform(20, 300),
                    "model__gamma": loguniform(0.01, 50),
                    "model__reg_lambda": loguniform(1, 100),
                    "model__reg_alpha": loguniform(0.01, 50),
                    "model__subsample": uniform(0.5, 0.3),
                    "model__colsample_bytree": uniform(0.4, 0.4),
                    "model__max_bin": randint(32, 257),
                    "prep__cat__onehot__min_frequency": [0.005, 0.01, 0.02, 0.05]}, 60),
    "mlp": (lambda seed: build_mlp(seed=seed),
            {"model__hidden_layer_sizes": [(32,), (64,), (128,), (64, 32), (128, 64), (128, 64, 32)],
             "model__alpha": loguniform(1e-5, 1e-1),
             "model__learning_rate_init": loguniform(1e-4, 1e-2),
             "model__batch_size": [128, 256, 512]}, 20), 
}

MAX_GAP = 0.05                      


def pick_within_gap(cv_results) -> int:
    """Best CV RMSE among candidates with gap <= MAX_GAP; if none passes, the smallest gap."""
    gap = np.asarray(cv_results["mean_train_r2"]) - np.asarray(cv_results["mean_test_r2"])
    ok = np.flatnonzero(gap <= MAX_GAP)
    if ok.size == 0:
        return int(np.argmin(gap))
    neg_rmse = np.asarray(cv_results["mean_test_rmse"])              # higher is better
    return int(ok[np.argmax(neg_rmse[ok])])


def fold_fingerprint(row_ids, folds) -> str:
    """Hash of the ordered row ids plus every fold's lengths and positions."""
    h = hashlib.sha256()
    ids = np.asarray(row_ids, dtype=np.int64)
    h.update(np.int64(len(ids)).tobytes() + ids.tobytes())
    for fit, score in folds:
        for part in (fit, score):
            part = np.asarray(part, dtype=np.int64)
            h.update(np.int64(len(part)).tobytes() + part.tobytes())
    return h.hexdigest()[:16]


def _check_folds(folds, n_rows) -> None:
    if len(folds) < 2:
        raise ValueError("need at least 2 folds")
    scored = []
    for k, (fit, score) in enumerate(folds):
        fit, score = np.asarray(fit), np.asarray(score)
        if fit.size == 0 or score.size == 0:
            raise ValueError(f"fold {k} is empty")
        if min(fit.min(), score.min()) < 0 or max(fit.max(), score.max()) >= n_rows:
            raise ValueError(f"fold {k} has positions outside 0..{n_rows - 1}")
        if np.intersect1d(fit, score).size:
            raise ValueError(f"fold {k}: fit and score rows overlap")
        scored.append(score)
    scored = np.concatenate(scored)
    if len(scored) != n_rows or len(np.unique(scored)) != n_rows:
        raise ValueError("every row must be scored in exactly one fold")


def _check_same_folds(saved: dict, name: str, fingerprint: str) -> None:
    clash = [m for m, s in saved.items() if m != name and s["fold_fingerprint"] != fingerprint]
    if clash:
        raise ValueError(f"saved results for {clash} used different folds or rows; "
                         f"re-run them or delete {SUMMARY_FILE}")


def _describe(dist):
    """Plain-text version of one search-space entry, for the JSON record."""
    if isinstance(dist, list):
        return dist
    name, a = dist.dist.name, dist.args
    if name == "randint":
        return f"integers {a[0]} to {a[1] - 1}"
    if name == "uniform":
        return f"uniform {a[0]} to {round(a[0] + a[1], 6)}"
    return f"log-uniform {a[0]} to {a[1]}"


def _readable(cv_results: dict, n_folds: int) -> pd.DataFrame:
    """cv_results_ as a table: RMSE/MAE positive, mean/SD/SE from fold_summary for every candidate."""
    df = pd.DataFrame(cv_results).drop(columns="params")
    df = df.drop(columns=df.filter(like="std_test").columns)       # sklearn's std is ddof=0
    for metric in SCORING:
        cols = [f"split{k}_test_{metric}" for k in range(n_folds)]
        if metric in ("rmse", "mae"):
            df[cols] = -df[cols]
        stats = pd.DataFrame([fold_summary(row) for row in df[cols].to_numpy()])
        df[f"mean_test_{metric}"] = stats["mean"]
        df[f"sd_test_{metric}"], df[f"se_test_{metric}"] = stats["sd"], stats["se"]
    return df


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2,
                               default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def load_summary(out_dir: Path = OUT_DIR) -> dict:
    """Consolidated record of every model tuned so far ({} if none). compare.py reads this."""
    path = out_dir / SUMMARY_FILE
    return json.loads(path.read_text()) if path.exists() else {}


def tune_model(name, X, y, folds, seed, n_iter=None, out_dir=OUT_DIR, artifact_dir=ARTIFACT_DIR) -> dict:
    build, space, default_iter = SPECS[name]
    n_iter = default_iter if n_iter is None else n_iter
    if n_iter < 1:
        raise ValueError("n_iter must be positive")
    if not X.index.equals(y.index):
        raise ValueError("X and y are not in the same row order")
    _check_folds(folds, len(X))
    fingerprint = fold_fingerprint(X.index, folds)
    saved = load_summary(out_dir)
    _check_same_folds(saved, name, fingerprint)                     # before the long search

    pipe = build(seed)
    refit = pick_within_gap if name == "xgboost_v2" else "rmse"
    search = RandomizedSearchCV(pipe, space, n_iter=n_iter, scoring=SCORING, refit=refit,
                                cv=folds, random_state=seed, n_jobs=1,
                                error_score="raise", return_train_score=True).fit(X, y)
    results, best = _readable(search.cv_results_, len(folds)), search.best_index_

    best_cv = {}
    for metric in SCORING:
        scores = [float(results.loc[best, f"split{k}_test_{metric}"]) for k in range(len(folds))]
        best_cv[metric] = {"folds": scores, **fold_summary(scores)}
    summary = {"optimized_metric": "rmse", "seed": seed,
               "n_iter_requested": n_iter, "n_candidates": len(results),
               "n_folds": len(folds), "fold_fingerprint": fingerprint,
               "search_space": {k: _describe(v) for k, v in space.items()},
               "baseline_settings": pipe["model"].get_params(),
               "best_params": search.best_params_, "best_cv": best_cv,
              "gap_r2_pts": float(100 * (search.cv_results_["mean_train_r2"][best]
                                 - search.cv_results_["mean_test_r2"][best])),    
               "mean_cv_fit_seconds": float(results.loc[best, "mean_fit_time"]),
               "refit_seconds": float(search.refit_time_)}

    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / f"{name}_cv_results.csv", index=False)
    _dump(out_dir / f"{name}_best_params.json", summary)           # full record, not just params
    joblib.dump(search.best_estimator_, artifact_dir / f"{name}_best.joblib")
    _dump(out_dir / SUMMARY_FILE, {**saved, name: summary})
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Randomized search for the ADR regression models")
    p.add_argument("--model", choices=[*SPECS, "all"], default="all")
    p.add_argument("--n-iter", type=int, help="override the default budget")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = load_config(CONFIG_PATH)
    train, _ = load_regression_frames(cfg)                          # validation is not used here
    X, y = select_features(train, "regression")
    if not X.index.equals(train.index):
        raise ValueError("select_features changed the row order the folds rely on")
    folds = cv_folds(train, cfg)
    for name in (SPECS if args.model == "all" else [args.model]):
        s = tune_model(name, X, y, folds, cfg["project"]["random_seed"], args.n_iter)
        rmse = s["best_cv"]["rmse"]
        print(f"{name}: {s['n_candidates']} candidates, CV RMSE {rmse['mean']:.3f} "
              f"(SD {rmse['sd']:.3f}, SE {rmse['se']:.3f})  {s['best_params']}")


if __name__ == "__main__":
    main()