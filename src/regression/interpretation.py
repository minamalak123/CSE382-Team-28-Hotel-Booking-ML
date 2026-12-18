"""Interpretation of the selected regression model (train and validation only).

The frozen model is refit on TRAIN only (final_model.joblib was fit on train + val,
so scoring it on val would be unfair) and scored on VALIDATION. The test split is
never loaded.

  permutation_importance.csv / .png  rise in val RMSE when one raw column is shuffled
  pred_vs_actual_val.png             predicted vs actual ADR on validation rows

Run: python -m src.regression.interpretation
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score

from src.data.eda import CONFIG_PATH, load_config
from src.features.feature_lists import select_features
from src.regression.compare import FREEZE_FILE
from src.regression.data import load_regression_frames
from src.regression.models import make_pipeline
from src.regression.plots import BLUE, GRID, ORANGE, TEXT, TEXT_2

OUT = Path("outputs/regression/interpretation")
N_REPEATS = 5
TOP = 15


def importance_table(pipe, X, y, seed, n_repeats=N_REPEATS):
    """Mean and SD of the rise in RMSE when each raw column is shuffled, largest first."""
    res = permutation_importance(pipe, X, y, scoring="neg_root_mean_squared_error",
                                 n_repeats=n_repeats, random_state=seed)
    table = pd.DataFrame({"feature": X.columns, "rmse_rise_mean": res.importances_mean,
                          "rmse_rise_sd": res.importances_std})
    return table.sort_values("rmse_rise_mean", ascending=False, ignore_index=True)


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)


def plot_importance(table, model, path):
    top = table.head(TOP).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.barh(top["feature"], top["rmse_rise_mean"], xerr=top["rmse_rise_sd"], color=BLUE,
            edgecolor="white", height=0.7, zorder=2,
            error_kw={"ecolor": TEXT_2, "capsize": 3, "elinewidth": 1})
    for yi, (m, sd) in enumerate(zip(top["rmse_rise_mean"], top["rmse_rise_sd"])):
        ax.text(m + sd, yi, f"  +{m:.2f}", va="center", fontsize=8, color=TEXT)
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set(xlabel="Rise in validation RMSE when the column is shuffled (mean ± SD, "
                  f"{N_REPEATS} repeats)",
           title=f"Permutation importance, {model} (fit on train, scored on validation), top {TOP}")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_pred_vs_actual(y, pred, model, path):
    rmse, r2 = mean_squared_error(y, pred) ** 0.5, r2_score(y, pred)
    lo, hi = 0, max(y.max(), pred.max()) * 1.03
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.scatter(y, pred, s=8, alpha=0.2, color=BLUE, linewidths=0, zorder=2,
               label=f"validation booking (n = {len(y):,})")
    ax.plot([lo, hi], [lo, hi], ls="--", lw=1.5, color=ORANGE, zorder=3, label="perfect prediction")
    ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal", xlabel="Actual ADR",
           ylabel="Predicted ADR", title=f"Predicted vs actual ADR, {model} (fit on train)")
    ax.text(0.03, 0.97, f"val RMSE {rmse:.2f}\nval R² {r2:.3f}", transform=ax.transAxes,
            va="top", fontsize=9, color=TEXT)
    ax.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run(train, val, frozen, seed, out_dir=OUT, n_repeats=N_REPEATS):
    """Refit the frozen model on train, explain it on val; returns the importance table."""
    name = frozen["selected_model"]
    X_tr, y_tr = select_features(train, "regression")
    X_va, y_va = select_features(val, "regression")
    pipe = make_pipeline(name, frozen["best_params"], seed).fit(X_tr, y_tr)

    out_dir.mkdir(parents=True, exist_ok=True)
    table = importance_table(pipe, X_va, y_va, seed, n_repeats)
    table.round(4).to_csv(out_dir / "permutation_importance.csv", index=False)
    plot_importance(table, name, out_dir / "permutation_importance.png")
    plot_pred_vs_actual(y_va, pipe.predict(X_va), name, out_dir / "pred_vs_actual_val.png")
    return table


def main():
    cfg = load_config(CONFIG_PATH)
    train, val = load_regression_frames(cfg)            # the test split is never loaded
    frozen = json.loads(FREEZE_FILE.read_text())
    table = run(train, val, frozen, cfg["project"]["random_seed"])
    print(table.head(TOP).round(3).to_string(index=False))
    print(f"Saved to {OUT}/")


if __name__ == "__main__":
    main()
