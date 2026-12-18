"""PNG charts of the saved regression results.

Reads CSV/JSON files that earlier steps already wrote. It trains nothing and
never loads data, so the test set is not touched again (test charts only read
test_results*.csv written by final_eval.py).

Run: python -m src.regression.plots
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path("outputs/regression")
OUT = RESULTS / "plots"
MODELS = ["ridge", "decision_tree", "random_forest", "xgboost", "mlp"]

# Same colors and inks as the classification charts, so the report looks like one piece.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
BAR = {"edgecolor": "white", "linewidth": 2, "zorder": 2,
       "error_kw": {"ecolor": TEXT_2, "capsize": 3, "elinewidth": 1}}


def tick(model, selected=None):
    """'random_forest' -> 'random forest'; the selected model gets a second line."""
    label = model.replace("_", " ")
    return label + "\n(selected)" if model == selected else label


def label_bars(ax, xs, heights, tops=None, fmt="{:.2f}"):
    """Write each bar's value just above its error bar (or marker)."""
    tops = heights if tops is None else tops
    for x, h, top in zip(xs, heights, tops):
        ax.text(x, top, " " + fmt.format(h), ha="center", va="bottom", fontsize=8, color=TEXT)


def finish(fig, ax, path, ncol=4, legend_y=-0.14):
    """Shared styling (light grid, no top/right frame, legend below) and save."""
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    for t in ax.get_xticklabels():
        if "(selected)" in t.get_text():
            t.set_fontweight("bold")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, legend_y), ncol=ncol,
                  frameon=False, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_default_vs_tuned(comp, selected, path):
    """1. CV RMSE (mean ± SD) default vs tuned; diamonds = validation RMSE."""
    x, w = np.arange(len(MODELS)), 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, (kind, color, name) in enumerate([("default", BLUE, "default"),
                                             ("tuned_unrestricted", ORANGE, "tuned")]):
        part = comp[comp["kind"] == kind].set_index("model").reindex(MODELS)
        pos = x + (i - 0.5) * (w + 0.02)
        ax.bar(pos, part["cv_RMSE_mean"], w, yerr=part["cv_RMSE_sd"], color=color,
               label=f"{name} (CV mean ± SD)", **BAR)
        ax.scatter(pos, part["val_RMSE"], marker="D", s=30, color=TEXT, zorder=3,
                   label="validation RMSE" if i == 0 else None)
        tops = np.maximum(part["cv_RMSE_mean"] + part["cv_RMSE_sd"], part["val_RMSE"]) + 0.6
        label_bars(ax, pos, part["cv_RMSE_mean"], tops)
    mean_rmse = comp.loc[comp["model"] == "mean_predictor", "cv_RMSE_mean"].iloc[0]
    ax.axhline(mean_rmse, ls="--", lw=1, color=TEXT_2, zorder=1,
               label=f"predict the mean = {mean_rmse:.1f}")
    ax.set(ylabel="RMSE of ADR (lower is better)", ylim=(0, mean_rmse * 1.1),
           title="Default vs tuned RMSE (bars: 5-fold CV on train, diamonds: validation)")
    ax.set_xticks(x, [tick(m, selected) for m in MODELS])
    return finish(fig, ax, path)


def plot_overfitting(comp, selected, path):
    """2. Train RMSE vs CV RMSE of each tuned model; the space between them is overfitting."""
    part = comp[comp["kind"] == "tuned_unrestricted"].set_index("model").reindex(MODELS)
    x, w = np.arange(len(MODELS)), 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, (col, color, name) in enumerate([("train_RMSE", BLUE, "train (fit and scored on the same rows)"),
                                            ("cv_RMSE_mean", ORANGE, "5-fold CV (unseen rows)")]):
        pos = x + (i - 0.5) * (w + 0.02)
        ax.bar(pos, part[col], w, color=color, label=name, **BAR)
        label_bars(ax, pos, part[col])
    for xi, gap in zip(x, part["r2_gap_percentage_points"]):
        ax.text(xi, -0.15, f"R² gap {gap:.1f} pts", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7.5, color=TEXT_2)
    ax.set(ylabel="RMSE of ADR (lower is better)",
           title="Overfitting check on tuned models: train vs cross-validation RMSE")
    ax.set_xticks(x, [tick(m, selected) for m in MODELS])
    ax.tick_params(axis="x", pad=2)
    fig.subplots_adjust(bottom=0.25)
    return finish(fig, ax, path, ncol=2, legend_y=-0.21)


def plot_year_ablation(paired, path):
    """3. CV RMSE increase when ArrivalDateYear is removed (mean ± SE over paired folds)."""
    part = paired.set_index("model").reindex(MODELS)
    x = np.arange(len(MODELS))
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.bar(x, part["cv_RMSE_diff_mean"], 0.55, yerr=part["cv_RMSE_diff_se"], color=ORANGE, **BAR)
    for xi, d, se, worse in zip(x, part["cv_RMSE_diff_mean"], part["cv_RMSE_diff_se"],
                                part["folds_worse"]):
        ax.text(xi, d + se + 0.03, f"+{d:.2f}\n(worse in {worse}/5 folds)", ha="center",
                va="bottom", fontsize=8, color=TEXT)
    ax.axhline(0, color=TEXT, lw=0.8, zorder=3)
    ax.set(ylabel="Increase in CV RMSE without year", ylim=(0, part["cv_RMSE_diff_mean"].max() * 1.35),
           title="Year ablation on tuned models (5-fold CV on train, paired by fold, ± SE)")
    ax.set_xticks(x, [tick(m) for m in MODELS])
    return finish(fig, ax, path)


def plot_temporal(temporal, path):
    """4. Fit on 2015-16, score on 2017: RMSE with and without year vs a naive baseline."""
    x, w = np.arange(len(MODELS)), 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, (on, color, name) in enumerate([(True, BLUE, "with year"), (False, ORANGE, "without year")]):
        part = temporal[temporal["year_in_features"] == on].set_index("model").reindex(MODELS)
        pos = x + (i - 0.5) * (w + 0.02)
        ax.bar(pos, part["RMSE"], w, color=color, label=f"{name} (2017 RMSE)", **BAR)
        label_bars(ax, pos, part["RMSE"], fmt="{:.1f}")
    naive = temporal["naive_RMSE"].iloc[0]
    ax.axhline(naive, ls="--", lw=1, color=TEXT_2, zorder=1,
               label=f"naive (2015-16 mean) = {naive:.1f}")
    ax.set(ylabel="RMSE of ADR on 2017 (lower is better)", ylim=(0, temporal["RMSE"].max() * 1.12),
           title="Temporal stress test: fit on 2015-2016 train rows, score 2017 train rows")
    ax.set_xticks(x, [tick(m) for m in MODELS])
    return finish(fig, ax, path, ncol=3)


def plot_test(test, test_gap, path):
    """5. Test RMSE of the two frozen picks: best CV RMSE vs best under the gap limit."""
    best = test[test["kind"] == "tuned_unrestricted"].set_index("model").reindex(MODELS)
    gap = test_gap.set_index("model").reindex(MODELS)
    x, w = np.arange(len(MODELS)), 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, (part, color, name) in enumerate([(best, BLUE, "tuned for best CV RMSE"),
                                             (gap, ORANGE, "tuned with R² gap ≤ 5 pts")]):
        pos = x + (i - 0.5) * (w + 0.02)
        ax.bar(pos, part["test_RMSE"], w, color=color, label=name, **BAR)
        label_bars(ax, pos, part["test_RMSE"])
        for px, sel in zip(pos, part["selected"]):
            if sel:
                ax.text(px, part["test_RMSE"].max() * 0.04, "selected", rotation=90,
                        ha="center", va="bottom", fontsize=8, color="white", fontweight="bold")
    mean_rmse = test.loc[test["model"] == "mean_predictor", "test_RMSE"].iloc[0]
    ax.axhline(mean_rmse, ls="--", lw=1, color=TEXT_2, zorder=1,
               label=f"predict the mean = {mean_rmse:.1f}")
    ax.set(ylabel="Test RMSE of ADR (lower is better)", ylim=(0, mean_rmse * 1.1),
           title="Held-out test set: the two frozen selections (scored once by final_eval)")
    ax.set_xticks(x, [tick(m) for m in MODELS])
    return finish(fig, ax, path, ncol=3)


def run(results=RESULTS, out=OUT):
    """Make all 5 PNGs from the saved result files; returns their paths."""
    comp = pd.read_csv(results / "comparison_val.csv")
    selected = json.loads((results / "selection_frozen.json").read_text())["selected_model"]
    return [
        plot_default_vs_tuned(comp, selected, out / "1_rmse_default_vs_tuned.png"),
        plot_overfitting(comp, selected, out / "2_overfitting_gap.png"),
        plot_year_ablation(pd.read_csv(results / "ablations/year_ablation_paired.csv"),
                           out / "3_year_ablation.png"),
        plot_temporal(pd.read_csv(results / "ablations/temporal_year_stress.csv"),
                      out / "4_temporal_stress.png"),
        plot_test(pd.read_csv(results / "test_results.csv"),
                  pd.read_csv(results / "test_results_gap_limited.csv"), out / "5_test_results.png"),
    ]


if __name__ == "__main__":
    for p in run():
        print("saved", p)
