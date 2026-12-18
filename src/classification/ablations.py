"""
ablations.py - How much do the questionable columns matter for the tuned models?

For every tuned model (best_params from outputs/classification/tuning/<NAME>_best.json),
four feature sets are scored with the same 5 grouped CV folds on TRAIN:
  default            all 27 classification columns (as tuned)
  strict             build(seed, strict=True): drops the "uncertain" Country and TotalOfSpecialRequests
  no_deposit         default pipeline with DepositType removed from its column list (via set_params,
                     so no shared Milestone 1 file is edited)
  strict_no_deposit  strict pipeline with DepositType also removed (drops all three questionable columns)
Validation and test are never used. Because all feature sets share the folds, the drop is
also reported per fold (paired): delta = F1(feature set) - F1(default), mean ± SD over 5 folds.

Writes outputs/classification/ablations/ablation_results.csv and ablation_f1_delta.png.

Run from the project root:
  python -m src.classification.ablations                    (all registered models)
  python -m src.classification.ablations --model knn

Complexity: 4 feature sets x 5 folds = 20 fits per model, each costing one training fit of that
model on ~38k rows (for the tuned Random Forest, about T · m · n log n). Space: one fitted model
per parallel fold.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.classification.baseline import cv_scores
from src.classification.data import load_classification_frames
from src.classification.evaluate import METRICS, fold_summary
from src.classification.models import available_models, get_model
from src.data.eda import CONFIG_PATH, load_config
from src.data.split import cv_folds
from src.features.feature_lists import select_features

RESULTS_DIR = Path("outputs/classification")
FEATURE_SETS = ("default", "strict", "no_deposit", "strict_no_deposit")
DROPPED_COLUMN = "DepositType"
COLORS = {"strict": "#f47230", "no_deposit": "#00b894", "strict_no_deposit": "#6c5ce7"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"


def load_best_params(name: str, results_dir: Path) -> dict:
    """best_params saved by tune.py for this model."""
    path = results_dir / "tuning" / f"{name}_best.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run python -m src.classification.tune --model {name}")
    return json.loads(path.read_text())["best_params"]


def without_column(pipe: Pipeline, column: str) -> Pipeline:
    """Remove one raw column from every column list of the 'prep' ColumnTransformer."""
    transformers = pipe.named_steps["prep"].transformers
    if not any(column in cols for _, _, cols in transformers):
        raise ValueError(f"{column} is not used by this pipeline")
    new = [(name, step, [c for c in cols if c != column]) for name, step, cols in transformers]
    return pipe.set_params(prep__transformers=new)


def raw_columns(pipe: Pipeline) -> list[str]:
    """Raw columns the (unfitted) preprocessor will feed to the model."""
    return [c for _, _, cols in pipe.named_steps["prep"].transformers for c in cols]


def build_variant(name: str, feature_set: str, seed: int, best_params: dict) -> Pipeline:
    """Tuned pipeline for one feature set."""
    module = get_model(name)
    if feature_set == "default":
        return module.build(seed).set_params(**best_params)
    if feature_set == "strict":
        return module.build(seed, strict=True).set_params(**best_params)
    if feature_set == "no_deposit":
        return without_column(module.build(seed).set_params(**best_params), DROPPED_COLUMN)
    if feature_set == "strict_no_deposit":
        return without_column(module.build(seed, strict=True).set_params(**best_params), DROPPED_COLUMN)
    raise ValueError(f"Unknown feature set '{feature_set}', expected one of {FEATURE_SETS}")


def paired_delta(scores: list, base: list) -> dict[str, float]:
    """Mean and SD over folds of (score - base) for the same folds."""
    diff = np.asarray(scores, dtype=float) - np.asarray(base, dtype=float)
    if not diff.any():
        return {"mean": 0.0, "sd": 0.0}
    summary = fold_summary(diff)
    return {"mean": summary["mean"], "sd": summary["sd"]}


def ablation_rows(name: str, seed: int, X: pd.DataFrame, y: pd.Series, folds: list,
                  best_params: dict) -> list[dict]:
    """One row per feature set for one model, all scored on the same CV folds."""
    fold_scores = {fs: cv_scores(build_variant(name, fs, seed, best_params), X, y, folds)
                   for fs in FEATURE_SETS}
    rows = []
    for fs in FEATURE_SETS:
        row = {"model": name, "config": "tuned", "feature_set": fs,
               "n_raw_features": len(raw_columns(build_variant(name, fs, seed, best_params)))}
        for m in METRICS:
            summary = fold_summary(fold_scores[fs][m])
            row[f"cv_{m}_mean"], row[f"cv_{m}_sd"] = summary["mean"], summary["sd"]
        delta = paired_delta(fold_scores[fs]["f1"], fold_scores["default"]["f1"])
        row["cv_f1_delta_mean"], row["cv_f1_delta_sd"] = delta["mean"], delta["sd"]
        rows.append(row)
    return rows


def plot_deltas(table: pd.DataFrame, path: Path) -> Path:
    """Bars: change in CV F1 vs the default feature set, per model (error bars = paired SD)."""
    part = table[table["feature_set"] != "default"]
    models = list(dict.fromkeys(part["model"]))
    variants = ("strict", "no_deposit", "strict_no_deposit")
    labels = {
        "strict": "strict (no Country, TotalOfSpecialRequests)",
        "no_deposit": "no_deposit (no DepositType)",
        "strict_no_deposit": "strict + no_deposit (all 3 dropped)",
    }
    x = np.arange(len(models))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    for i, fs in enumerate(variants):
        rows = part[part["feature_set"] == fs].set_index("model").reindex(models)
        pos = x + (i - (len(variants) - 1) / 2) * (width + 0.02)
        ax.bar(pos, rows["cv_f1_delta_mean"], width, yerr=rows["cv_f1_delta_sd"],
               color=COLORS[fs], edgecolor="white", linewidth=1.5, zorder=2,
               error_kw={"ecolor": TEXT_2, "capsize": 3, "elinewidth": 1},
               label=labels[fs])
        for px, d, sd in zip(pos, rows["cv_f1_delta_mean"], rows["cv_f1_delta_sd"]):
            edge = d - sd if d < 0 else d + sd
            ax.text(px, edge + (-0.002 if d < 0 else 0.002), f"{d:+.3f}", ha="center",
                    va="top" if d < 0 else "bottom", fontsize=7.5, color=TEXT)
    ax.axhline(0, color=TEXT, lw=0.8, zorder=3)
    low = min(0.0, float((part["cv_f1_delta_mean"] - part["cv_f1_delta_sd"]).min()))
    ax.set_ylim(low * 1.25 - 0.005, 0.01)
    ax.set(ylabel="Change in CV F1 vs all features",
           title="Feature ablations on tuned models (5-fold CV on train, paired by fold)")
    ax.set_xticks(x, [m.replace("_", " ") for m in models])
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run(names: list[str], cfg: dict, train: pd.DataFrame,
        results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Score every model x feature set on train CV and save the table and chart."""
    seed = cfg["project"]["random_seed"]
    X, y = select_features(train, "classification")
    folds = cv_folds(train, cfg)
    rows = []
    for name in names:
        rows += ablation_rows(name, seed, X, y, folds, load_best_params(name, results_dir))
    table = pd.DataFrame(rows).round(4)
    out_dir = results_dir / "ablations"
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "ablation_results.csv", index=False)
    plot_deltas(table, out_dir / "ablation_f1_delta.png")
    return table


def tuning_check(table: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    """Default rows vs the CV F1 that tune.py recorded (same folds and params, so they should agree)."""
    rows = []
    for _, row in table[table["feature_set"] == "default"].iterrows():
        path = results_dir / "tuning" / f"{row['model']}_results.csv"
        if path.exists():
            tuned = float(pd.read_csv(path).loc[0, "cv_f1_mean"])
            rows.append({"model": row["model"], "ablation_cv_f1": row["cv_f1_mean"],
                         "tuning_cv_f1": tuned, "abs_diff": round(abs(tuned - row["cv_f1_mean"]), 4)})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Feature ablations for the tuned classifiers (train CV)")
    ap.add_argument("--model", default="all", help="model NAME or 'all'")
    args = ap.parse_args(argv)
    cfg = load_config(CONFIG_PATH)
    train, _, _ = load_classification_frames(cfg)
    names = available_models() if args.model == "all" else [args.model]
    table = run(names, cfg, train)
    cols = ["model", "feature_set", "n_raw_features", "cv_f1_mean", "cv_f1_sd",
            "cv_f1_delta_mean", "cv_f1_delta_sd", "cv_roc_auc_mean"]
    print(table[cols].to_string(index=False))
    print("\nConsistency with the tuning runs (default feature set):")
    print(tuning_check(table, RESULTS_DIR).to_string(index=False))
    print(f"Saved to {RESULTS_DIR / 'ablations'}/")


if __name__ == "__main__":
    main()
