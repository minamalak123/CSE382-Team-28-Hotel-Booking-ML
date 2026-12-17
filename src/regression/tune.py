import argparse
import hashlib
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from src.data.eda import CONFIG_PATH, load_config
from src.data.split import cv_folds
from src.features.feature_lists import select_features
from src.regression.data import load_regression_frames
from src.regression.evaluate import SCORING, fold_summary
from src.regression.models import BUILDERS

OUT_DIR = Path("outputs/regression/tuning")
ARTIFACT_DIR = Path("artifacts/regression")
SUMMARY_FILE = "tuning_summary.json"

SPECS = {
    "ridge": (BUILDERS["ridge"],
              {"model__alpha": np.logspace(-3, 3, 13).tolist()}, 13),   # 13 values, all tried
    "decision_tree": (BUILDERS["decision_tree"],
                      {"model__max_depth": [None, *range(4, 31)],
                       "model__min_samples_split": randint(2, 61),
                       "model__min_samples_leaf": randint(1, 101)}, 50),
    "random_forest": (BUILDERS["random_forest"],
                      {"model__n_estimators": randint(100, 301),
                       "model__max_depth": [None, *range(8, 41)],
                       "model__min_samples_leaf": randint(1, 21),
                       "model__max_features": uniform(0.2, 0.6)}, 30),
    "xgboost": (BUILDERS["xgboost"],
                {"model__n_estimators": randint(100, 1201),
                 "model__learning_rate": loguniform(0.01, 0.3),
                 "model__max_depth": randint(3, 11),
                 "model__min_child_weight": loguniform(1, 100),
                 "model__gamma": uniform(0, 20),
                 "model__reg_alpha": [0.0, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0],
                 "model__reg_lambda": loguniform(0.1, 100),
                 "model__subsample": uniform(0.5, 0.5),
                 "model__colsample_bytree": uniform(0.5, 0.5),
                 "model__max_bin": randint(32, 257),
                 "prep__cat__onehot__min_frequency": [0.005, 0.01, 0.02, 0.05]}, 60),
    "mlp": (BUILDERS["mlp"],
            {"model__hidden_layer_sizes": [(32,), (64,), (128,), (64, 32), (128, 64), (128, 64, 32)],
             "model__alpha": loguniform(1e-5, 1.0),
             "model__learning_rate_init": loguniform(1e-4, 1e-2),
             "model__batch_size": [128, 256, 512]}, 30),
}

MAX_GAP_POINTS = 5.0        # used only for the extra gap-limited view, never to choose the winner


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


def _table(searches, sources, n_folds) -> pd.DataFrame:
    """One row per candidate, RMSE/MAE positive, mean/SD/SE from fold_summary."""
    rows = []
    for search in searches:
        r = search.cv_results_
        for i, params in enumerate(r["params"]):
            row = {"params": json.dumps(params)}
            for metric in SCORING:
                sign = 1 if metric == "r2" else -1
                cv = [float(sign * r[f"split{k}_test_{metric}"][i]) for k in range(n_folds)]
                train = [float(sign * r[f"split{k}_train_{metric}"][i]) for k in range(n_folds)]
                s = fold_summary(cv)
                row.update({f"mean_cv_{metric}": s["mean"], f"sd_cv_{metric}": s["sd"],
                            f"se_cv_{metric}": s["se"],
                            f"mean_fold_train_{metric}": float(np.mean(train))})
                row.update({f"fold{k}_cv_{metric}": v for k, v in enumerate(cv)})
                row.update({f"fold{k}_train_{metric}": v for k, v in enumerate(train)})
            row["r2_gap_percentage_points"] = 100 * (row["mean_fold_train_r2"] - row["mean_cv_r2"])
            row["mean_fit_seconds"] = float(r["mean_fit_time"][i])
            rows.append(row)
    df = pd.DataFrame(rows)
    df.insert(0, "source", sources)
    return df


def best_within_gap(table):
    """Row label of the lowest-RMSE candidate within the gap limit, or None if no candidate passes."""
    ok = table[table["r2_gap_percentage_points"] <= MAX_GAP_POINTS]
    return None if ok.empty else ok["mean_cv_rmse"].idxmin()


def _record(table, params, i, n_folds) -> dict:
    """The saved description of candidate i."""
    row = table.loc[i]
    best_cv = {}
    for metric in SCORING:
        folds = [float(row[f"fold{k}_cv_{metric}"]) for k in range(n_folds)]
        best_cv[metric] = {"folds": folds, **fold_summary(folds)}
    return {"source": row["source"], "best_params": params[i], "best_cv": best_cv,
            "r2_gap_percentage_points": float(row["r2_gap_percentage_points"]),
            "mean_cv_fit_seconds": float(row["mean_fit_seconds"])}


def _write_rankings(out_dir: Path, models) -> None:
    """The three views over every candidate of every model tuned so far."""
    every = pd.concat([pd.read_csv(out_dir / f"{m}_cv_results.csv") for m in models],
                      ignore_index=True)
    by_rmse = every.sort_values("mean_cv_rmse")
    by_rmse.to_csv(out_dir / "ranking_by_cv_rmse.csv", index=False)
    every.sort_values("r2_gap_percentage_points").to_csv(out_dir / "ranking_by_gap.csv", index=False)
    by_rmse[by_rmse["r2_gap_percentage_points"] <= MAX_GAP_POINTS].to_csv(
        out_dir / "ranking_gap_limited.csv", index=False)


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
    common = dict(scoring=SCORING, refit=False, cv=folds, n_jobs=1,
                  error_score="raise", return_train_score=True)
    random = RandomizedSearchCV(pipe, space, n_iter=n_iter, random_state=seed, **common).fit(X, y)
    default = GridSearchCV(pipe, {}, **common).fit(X, y)     # empty grid = the default settings only

    params = [{}, *random.cv_results_["params"]]
    sources = ["default", *["random"] * len(random.cv_results_["params"])]
    table = _table([default, random], sources, len(folds))
    table.insert(0, "model", name)
    table["fold_fingerprint"] = fingerprint

    best = table["mean_cv_rmse"].idxmin()
    limited = best_within_gap(table)
    final = build(seed).set_params(**params[best])
    start = time.perf_counter()
    final.fit(X, y)
    refit_seconds = time.perf_counter() - start

    summary = {"optimized_metric": "rmse", "seed": seed,
               "n_iter_requested": n_iter, "n_candidates": len(table),
               "n_folds": len(folds), "fold_fingerprint": fingerprint,
               "search_space": {k: _describe(v) for k, v in space.items()},
               "baseline_settings": pipe["model"].get_params(),
               **_record(table, params, best, len(folds)),
               "default": _record(table, params, 0, len(folds)),
               "best_constrained": (None if limited is None
                                    else _record(table, params, limited, len(folds))),
               "refit_seconds": refit_seconds}

    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / f"{name}_cv_results.csv", index=False)
    _dump(out_dir / f"{name}_best_params.json", summary)           # full record, not just params
    joblib.dump(final, artifact_dir / f"{name}_best.joblib")
    saved = {**saved, name: summary}
    _dump(out_dir / SUMMARY_FILE, saved)
    _write_rankings(out_dir, saved)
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
              f"(SD {rmse['sd']:.3f}, SE {rmse['se']:.3f}), gap {s['r2_gap_percentage_points']:.1f} "
              f"[{s['source']}]  {s['best_params']}")
        limited = s["best_constrained"]
        print(f"  gap <= {MAX_GAP_POINTS:g}: " + ("no eligible candidate" if limited is None else
              f"CV RMSE {limited['best_cv']['rmse']['mean']:.3f} [{limited['source']}]"))


if __name__ == "__main__":
    main()