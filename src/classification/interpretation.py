"""
interpretation.py - Why does the selected model predict what it predicts, and where is it wrong?

Uses the frozen selection (outputs/classification/final/selection_frozen.json) and VALIDATION only.
Every model is rebuilt from tuning/<NAME>_best.json and fit on train (agreements v3), so the result
does not depend on which computer ran the tuning.

Writes to outputs/classification/interpretation/:
  permutation_importance.csv / .png   selected model: drop in val F1 when one raw column is shuffled
  logreg_coefficients.csv / .png      tuned Logistic Regression: the 15 largest coefficients
  error_by_group.csv / .png           selected model: val error rate by MarketSegment, DepositType,
                                      CustomerType and LeadTime bins

Run from the project root:
  python -m src.classification.interpretation

Complexity (n_val rows, p = 27 raw columns, r repeats):
  permutation importance  p · r predictions of the selected model on n_val rows
  error analysis          O(n_val) per grouping column
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.classification.ablations import load_best_params
from src.classification.baseline import fit_and_validate
from src.classification.data import load_classification_frames
from src.classification.models import get_model
from src.data.eda import CONFIG_PATH, load_config
from src.features.feature_lists import select_features

RESULTS_DIR = Path("outputs/classification")
TOP_N = 15
N_REPEATS = 5
GROUP_COLUMNS = ("MarketSegment", "DepositType", "CustomerType", "LeadTimeBin")
LEAD_BINS = [-1, 7, 30, 90, 180, 365, np.inf]
LEAD_LABELS = ["0-7", "8-30", "31-90", "91-180", "181-365", ">365"]
MIN_GROUP_N = 30  # smaller groups stay in the CSV but are too noisy to plot

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"


def load_selection(results_dir: Path) -> dict:
    """The frozen selection; interpretation only makes sense once a model is chosen."""
    path = results_dir / "final" / "selection_frozen.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run python -m src.classification.select first")
    return json.loads(path.read_text())


def tuned_pipeline(name: str, seed: int, results_dir: Path) -> Pipeline:
    """The tuned model rebuilt from its best_params (not yet fitted)."""
    return get_model(name).build(seed).set_params(**load_best_params(name, results_dir))


def permutation_table(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, seed: int,
                      n_repeats: int = N_REPEATS) -> pd.DataFrame:
    """Mean and SD of the F1 drop when each raw column is shuffled, largest first."""
    result = permutation_importance(pipe, X, y, scoring="f1", n_repeats=n_repeats,
                                    random_state=seed, n_jobs=-1)
    table = pd.DataFrame({"feature": X.columns, "f1_drop_mean": result.importances_mean,
                          "f1_drop_sd": result.importances_std})
    return table.sort_values("f1_drop_mean", ascending=False, ignore_index=True)


def logreg_coefficients(pipe: Pipeline) -> pd.DataFrame:
    """Coefficients of a fitted Logistic Regression pipeline on its encoded columns, by |size|."""
    names = pipe.named_steps["prep"].get_feature_names_out()
    coef = pipe.named_steps["model"].coef_[0]
    table = pd.DataFrame({"feature": names, "coefficient": coef, "abs_coefficient": np.abs(coef)})
    return table.sort_values("abs_coefficient", ascending=False, ignore_index=True)


def lead_time_bins(lead_time: pd.Series) -> pd.Series:
    """LeadTime in days, grouped into ordered bins."""
    return pd.cut(lead_time, bins=LEAD_BINS, labels=LEAD_LABELS)


def error_by_group(frame: pd.DataFrame, y_true: pd.Series, y_pred, column: str) -> pd.DataFrame:
    """Per group: rows, true cancel rate, error rate, false positives and false negatives."""
    df = pd.DataFrame({"group": frame[column].astype(str).to_numpy(), "y": np.asarray(y_true),
                       "pred": np.asarray(y_pred)})
    df["error"] = df["y"] != df["pred"]
    df["fp"] = (df["pred"] == 1) & (df["y"] == 0)
    df["fn"] = (df["pred"] == 0) & (df["y"] == 1)
    out = df.groupby("group", sort=False).agg(n=("y", "size"), cancel_rate=("y", "mean"),
                                              error_rate=("error", "mean"),
                                              false_positives=("fp", "sum"),
                                              false_negatives=("fn", "sum")).reset_index()
    out.insert(0, "column", column)
    if column == "LeadTimeBin":
        order = {label: i for i, label in enumerate(LEAD_LABELS)}
        return out.sort_values("group", key=lambda s: s.map(order), ignore_index=True)
    return out.sort_values("n", ascending=False, ignore_index=True)


def error_analysis(val: pd.DataFrame, y_true: pd.Series, y_pred) -> pd.DataFrame:
    """error_by_group for every grouping column, stacked."""
    frame = val.assign(LeadTimeBin=lead_time_bins(val["LeadTime"]))
    return pd.concat([error_by_group(frame, y_true, y_pred, c) for c in GROUP_COLUMNS],
                     ignore_index=True)


def _style(ax) -> None:
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)


def plot_importance(table: pd.DataFrame, model: str, path: Path) -> Path:
    """Horizontal bars of the top permutation importances (error bars = SD over repeats)."""
    top = table.head(TOP_N).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.barh(top["feature"], top["f1_drop_mean"], xerr=top["f1_drop_sd"], color=BLUE,
            edgecolor="white", linewidth=2, error_kw={"ecolor": TEXT_2, "capsize": 2}, zorder=2)
    for yi, (v, sd) in enumerate(zip(top["f1_drop_mean"], top["f1_drop_sd"])):
        ax.text(max(v, 0) + sd + 0.002, yi, f"{v:.3f}", va="center", fontsize=8, color=TEXT)
    ax.axvline(0, color=TEXT, lw=0.8)
    ax.set(xlabel="Drop in validation F1 when the column is shuffled",
           title=f"Permutation importance: {model.replace('_', ' ')} (top {TOP_N}, validation)")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_coefficients(table: pd.DataFrame, path: Path) -> Path:
    """Horizontal bars of the largest Logistic Regression coefficients, coloured by sign."""
    top = table.head(TOP_N).iloc[::-1]
    colors = [ORANGE if c > 0 else BLUE for c in top["coefficient"]]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.barh(top["feature"], top["coefficient"], color=colors, edgecolor="white", linewidth=2, zorder=2)
    for yi, c in enumerate(top["coefficient"]):
        ax.text(c + (0.01 if c > 0 else -0.01), yi, f"{c:+.2f}", va="center",
                ha="left" if c > 0 else "right", fontsize=8, color=TEXT)
    ax.axvline(0, color=TEXT, lw=0.8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    ax.legend(handles, ["raises cancellation odds", "lowers cancellation odds"], frameon=False,
              fontsize=8, loc="lower right")
    ax.set(xlabel="Coefficient (log-odds per unit of the scaled / one-hot column)",
           title=f"Tuned Logistic Regression: {TOP_N} largest coefficients")
    _style(ax)
    lim = top["coefficient"].abs().max() * 1.3
    ax.set_xlim(-lim, lim)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plottable(table: pd.DataFrame) -> pd.DataFrame:
    """Groups large enough to plot (n >= MIN_GROUP_N)."""
    return table[table["n"] >= MIN_GROUP_N]


def plot_errors(table: pd.DataFrame, overall: float, model: str, path: Path) -> Path:
    """Small multiples: validation error rate per group, dashed line = overall error rate."""
    shown = plottable(table)
    xmax = max(0.3, float(shown["error_rate"].max()) * 1.2)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    for ax, column in zip(axes.flat, GROUP_COLUMNS):
        part = shown[shown["column"] == column].iloc[::-1]
        labels = [f"{g} (n={n:,})" for g, n in zip(part["group"], part["n"])]
        ax.barh(labels, part["error_rate"], color=BLUE, edgecolor="white", linewidth=2, zorder=2)
        for yi, v in enumerate(part["error_rate"]):
            ax.text(v + 0.005, yi, f"{v:.1%}", va="center", fontsize=7, color=TEXT)
        ax.axvline(overall, color=TEXT_2, ls="--", lw=1, zorder=3)
        ax.set_title(column, fontsize=10)
        ax.set_xlim(0, xmax)
        ax.tick_params(labelsize=7)
        _style(ax)
    fig.suptitle(f"{model.replace('_', ' ')}: validation error rate by group "
                 f"(groups with n >= {MIN_GROUP_N}; dashed = overall {overall:.1%})", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run(cfg: dict, train: pd.DataFrame, val: pd.DataFrame, results_dir: Path = RESULTS_DIR,
        n_repeats: int = N_REPEATS) -> dict:
    """Fit the selected and the Logistic Regression models on train, explain them on val."""
    seed = cfg["project"]["random_seed"]
    selection = load_selection(results_dir)
    name = selection["model"]
    X_tr, y_tr = select_features(train, "classification")
    X_va, y_va = select_features(val, "classification")
    out_dir = results_dir / "interpretation"
    out_dir.mkdir(parents=True, exist_ok=True)

    pipe, _, metrics, y_pred = fit_and_validate(tuned_pipeline(name, seed, results_dir), X_tr, y_tr, X_va, y_va)
    importance = permutation_table(pipe, X_va, y_va, seed, n_repeats)
    importance.round(4).to_csv(out_dir / "permutation_importance.csv", index=False)
    plot_importance(importance, name, out_dir / "permutation_importance.png")

    errors = error_analysis(val, y_va, y_pred)
    errors.round(4).to_csv(out_dir / "error_by_group.csv", index=False)
    overall_error = float(np.mean(np.asarray(y_va) != np.asarray(y_pred)))
    plot_errors(errors, overall_error, name, out_dir / "error_by_group.png")

    logreg = tuned_pipeline("logistic_regression", seed, results_dir).fit(X_tr, y_tr)
    coefs = logreg_coefficients(logreg)
    coefs.round(4).to_csv(out_dir / "logreg_coefficients.csv", index=False)
    plot_coefficients(coefs, out_dir / "logreg_coefficients.png")

    return {"model": name, "val_f1": metrics["f1"], "frozen_val_f1": selection.get("val_f1"),
            "overall_error": overall_error, "importance": importance, "coefficients": coefs,
            "errors": errors}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Interpret the selected classifier on validation")
    ap.add_argument("--repeats", type=int, default=N_REPEATS, help="permutation repeats per column")
    args = ap.parse_args(argv)
    cfg = load_config(CONFIG_PATH)
    train, val, _ = load_classification_frames(cfg)
    out = run(cfg, train, val, RESULTS_DIR, args.repeats)
    print(f"Selected model: {out['model']}  val F1 rebuilt = {out['val_f1']:.4f}  "
          f"(frozen selection says {out['frozen_val_f1']})  val error rate = {out['overall_error']:.4f}")
    print("\nPermutation importance (top 10):")
    print(out["importance"].head(10).round(4).to_string(index=False))
    print("\nLogistic Regression coefficients (top 10):")
    print(out["coefficients"].head(10)[["feature", "coefficient"]].round(3).to_string(index=False))
    print(f"\nSaved to {RESULTS_DIR / 'interpretation'}/")


if __name__ == "__main__":
    main()
