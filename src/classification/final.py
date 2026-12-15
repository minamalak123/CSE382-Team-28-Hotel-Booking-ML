import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay
from sklearn.pipeline import Pipeline

from src.classification.baseline import TASK, output_dirs
from src.classification.data import load_classification_frames
from src.classification.evaluate import METRICS, classification_metrics, save_confusion_matrix
from src.classification.models import MODEL_MODULES, get_model
from src.data.eda import CONFIG_PATH, load_config
from src.features.feature_lists import select_features

DEFAULT_THRESHOLD = 0.5


def read_selection(final_dir: Path) -> dict:
    """The frozen selection; the test set may not be used without it."""
    path = final_dir / "selection_frozen.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run python -m src.classification.select first "
                                "(the model must be chosen BEFORE the test set is used).")
    return json.loads(path.read_text())


def tuned_models(tuning_dir: Path) -> list[str]:
    """Registered models that have a tuning/<NAME>_best.json, in registry order."""
    return [name for name in MODEL_MODULES if (tuning_dir / f"{name}_best.json").exists()]


def rebuild_tuned_pipeline(name: str, seed: int, tuning_dir: Path, X_tr, y_tr) -> Pipeline:
    """build() + the saved best_params, fit on TRAIN only (same model tune.py refit)."""
    best = json.loads((tuning_dir / f"{name}_best.json").read_text())["best_params"]
    return get_model(name).build(seed).set_params(**best).fit(X_tr, y_tr)


def save_curves(curves: dict, y_test, final_dir: Path) -> None:
    """One ROC figure and one PR figure with a line per model."""
    for display, filename in ((RocCurveDisplay, "roc_curves_test.png"),
                              (PrecisionRecallDisplay, "pr_curves_test.png")):
        fig, ax = plt.subplots(figsize=(6, 5))
        for name, y_prob in curves.items():
            display.from_predictions(y_test, y_prob, name=name, ax=ax)
        ax.set_title(f"{filename.split('_')[0].upper()} curves - test set")
        fig.tight_layout()
        fig.savefig(final_dir / filename, dpi=120)
        plt.close(fig)


def append_log(final_dir: Path, selection: dict, names: list[str], forced: bool) -> None:
    """Every test run is recorded, so a forced re-run is visible in the repository."""
    log_path = final_dir / "test_runs_log.csv"
    entry = pd.DataFrame([{"run_at": datetime.now().isoformat(timespec="seconds"),
                           "selected_model": selection["model"], "models_scored": " ".join(names),
                           "forced": forced}])
    entry.to_csv(log_path, mode="a", header=not log_path.exists(), index=False)


def check_ready(final_dir: Path, names: list[str], force: bool) -> dict:
    """All refusals happen here, BEFORE the test set is even loaded. Returns the selection."""
    selection = read_selection(final_dir)
    if (final_dir / "test_results.csv").exists() and not force:
        raise RuntimeError("final/test_results.csv already exists: the test set was already used. "
                           "Use --force only for a technical re-run (it is logged).")
    if selection["model"] not in names:
        raise ValueError(f"Selected model {selection['model']} has no tuned results among {names}")
    return selection


def run_final(names: list[str], seed: int, train: pd.DataFrame, test: pd.DataFrame,
              out_dir: Path, force: bool = False) -> pd.DataFrame:
    """Rebuild every tuned model on TRAIN, score it once on TEST; write results, plots and log."""
    final_dir = out_dir / "final"
    tuning_dir = out_dir / "tuning"
    selection = check_ready(final_dir, names, force)

    X_tr, y_tr = select_features(train, TASK)
    X_test, y_test = select_features(test, TASK)
    rows, curves = [], {}
    for name in names:
        pipe = rebuild_tuned_pipeline(name, seed, tuning_dir, X_tr, y_tr)
        is_selected = name == selection["model"]
        threshold = selection["threshold"] if is_selected else DEFAULT_THRESHOLD
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)
        metrics = classification_metrics(y_test, y_pred, y_prob)
        rows.append({"model": name, "config": "tuned", "feature_set": "default",
                     **{f"test_{m}": metrics[m] for m in METRICS},
                     "threshold": threshold, "selected": is_selected})
        curves[name] = y_prob
        save_confusion_matrix(y_test, y_pred, f"{name} tuned - TEST",
                              final_dir / f"{name}_cm_test.png")

    save_curves(curves, y_test, final_dir)
    results = pd.DataFrame(rows).round(4)
    results.to_csv(final_dir / "test_results.csv", index=False)
    append_log(final_dir, selection, names, forced=force)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Final one-time test-set evaluation")
    parser.add_argument("--force", action="store_true", help="technical re-run (logged)")
    args = parser.parse_args()

    cfg = load_config(CONFIG_PATH)
    out_dir, _ = output_dirs(cfg)
    names = tuned_models(out_dir / "tuning")
    check_ready(out_dir / "final", names, args.force)
    train, _, test = load_classification_frames(cfg)
    results = run_final(names, cfg["project"]["random_seed"], train, test, out_dir, force=args.force)
    cols = ["model", "selected", "test_accuracy", "test_precision", "test_recall",
            "test_f1", "test_roc_auc", "test_pr_auc"]
    print(results[cols].to_string(index=False))
    print(f"\nSaved to {out_dir / 'final'}/  (this was the one test-set evaluation)")


if __name__ == "__main__":
    main()