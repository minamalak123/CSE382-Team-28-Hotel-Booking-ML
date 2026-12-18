import argparse
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from src.classification.data import load_classification_frames
from src.classification.evaluate import (CV_SCORING, METRICS, classification_metrics,
                                         fold_summary, save_confusion_matrix)
from src.classification.models import available_models, get_model
from src.data.eda import CONFIG_PATH, load_config
from src.data.split import cv_folds
from src.features.feature_lists import select_features

TASK = "classification"


def output_dirs(cfg: dict) -> tuple[Path, Path]:
    """Return (outputs/classification, artifacts/classification) from config.yaml paths."""
    return Path(cfg["paths"]["outputs"]) / TASK, Path(cfg["paths"]["artifacts"]) / TASK


def cv_scores(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, folds: list) -> dict[str, list]:
    """Score a fresh copy of the pipeline on every CV fold: {metric: [k scores]}."""
    result = cross_validate(clone(pipe), X, y, cv=folds, scoring=CV_SCORING, n_jobs=-1)
    return {m: list(result[f"test_{m}"]) for m in METRICS}


def fit_and_validate(pipe: Pipeline, X_tr, y_tr, X_va, y_va) -> tuple[Pipeline, float, dict, pd.Series]:
    """Fit on full train (timed), then score val. Returns (fitted pipe, seconds, val metrics, val predictions)."""
    start = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    seconds = time.perf_counter() - start
    y_pred = pipe.predict(X_va)
    metrics = classification_metrics(y_va, y_pred, pipe.predict_proba(X_va)[:, 1])
    return pipe, seconds, metrics, y_pred


def results_row(name: str, config: str, feature_set: str, cv: dict[str, list],
                val: dict[str, float], fit_seconds: float) -> dict:
    """One results row with the agreed columns."""
    row = {"model": name, "config": config, "feature_set": feature_set}
    for m in METRICS:
        summary = fold_summary(cv[m])
        row[f"cv_{m}_mean"] = summary["mean"]
        row[f"cv_{m}_sd"] = summary["sd"]
    for m in METRICS:
        row[f"val_{m}"] = val[m]
    row["fit_seconds"] = fit_seconds
    return row


def run_baseline(name: str, cfg: dict, train: pd.DataFrame, val: pd.DataFrame,
                 out_dir: Path, art_dir: Path) -> pd.DataFrame:
    """Baseline CV + val result for one model; writes CSV, PNG and the fitted pipeline."""
    seed = cfg["project"]["random_seed"]
    X_tr, y_tr = select_features(train, TASK)
    X_va, y_va = select_features(val, TASK)
    folds = cv_folds(train, cfg)
    pipe = get_model(name).build(seed)

    cv = cv_scores(pipe, X_tr, y_tr, folds)
    pipe, seconds, val_metrics, y_pred = fit_and_validate(pipe, X_tr, y_tr, X_va, y_va)

    result = pd.DataFrame([results_row(name, "baseline", "default", cv, val_metrics, seconds)]).round(4)
    folder = out_dir / "baseline"
    folder.mkdir(parents=True, exist_ok=True)
    result.to_csv(folder / f"{name}_results.csv", index=False)
    save_confusion_matrix(y_va, y_pred, f"{name} baseline - validation", folder / f"{name}_cm_val.png")
    art_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, art_dir / f"{name}_baseline.joblib")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline (untuned) classification results")
    parser.add_argument("--model", required=True, help="model NAME or 'all'")
    args = parser.parse_args()

    cfg = load_config(CONFIG_PATH)
    train, val, _ = load_classification_frames(cfg)
    out_dir, art_dir = output_dirs(cfg)
    names = available_models() if args.model == "all" else [args.model]
    for name in names:
        result = run_baseline(name, cfg, train, val, out_dir, art_dir)
        cols = ["model", "cv_f1_mean", "cv_f1_sd", "val_f1", "val_roc_auc", "fit_seconds"]
        print(result[cols].to_string(index=False))
    print(f"Saved to {out_dir / 'baseline'}/ and {art_dir}/")


if __name__ == "__main__":
    main()