"""
compare.py - One comparison table of every classification model, baseline vs tuned.

Reads the per-model result rows written by the shared runners (agreements v3):
  outputs/classification/baseline/<NAME>_results.csv   (config = baseline)
  outputs/classification/tuning/<NAME>_results.csv     (config = tuned)
and writes:
  outputs/classification/compare/model_comparison.csv
  outputs/classification/compare/f1_baseline_vs_tuned.png

Only CV (train folds) and validation numbers are used. A results file that holds
any test_ column is rejected, so this script can never report test scores.

Models come from the registry (models/__init__.py). Their role comes from the frozen selection
(final/selection_frozen.json, "models_compared"): models that were compared are "selection", any
other registered model is "bonus" (shown but never eligible). Without a frozen selection, every
model counts as "selection".

Run from the project root:
  python -m src.classification.compare             (all 4 models x 2 configs required)
  python -m src.classification.compare --partial   (whatever results exist so far)

Complexity (m registered models, c = 2 configs, k = 6 metrics):
  Time O(m · c · k), Space O(m · c · k). The inputs are a handful of one-row files.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.classification.models import MODEL_MODULES

RESULTS_DIR = Path("outputs/classification")
CONFIG_FOLDERS = {"baseline": "baseline", "tuned": "tuning"}
METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")
TRIVIAL_F1 = 0.5895  # always predicting "canceled" on validation (report section 1.2)

COLORS = {"baseline": "#257de0", "tuned": "#f47230"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"


def required_columns() -> list[str]:
    """Columns every results file must have (agreements v2)."""
    cols = ["model", "config", "feature_set", "fit_seconds"]
    for m in METRICS:
        cols += [f"cv_{m}_mean", f"cv_{m}_sd", f"val_{m}"]
    return cols


def read_result(path: Path, config: str) -> pd.DataFrame:
    """Read one results file and fail hard if it breaks the agreed format."""
    df = pd.read_csv(path)
    if len(df) != 1:
        raise ValueError(f"{path}: expected 1 row, found {len(df)}")
    missing = [c for c in required_columns() if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    leaked = [c for c in df.columns if c.startswith("test_")]
    if leaked:
        raise ValueError(f"{path}: test columns are not allowed here {leaked}")
    if df.loc[0, "config"] != config:
        raise ValueError(f"{path}: config is '{df.loc[0, 'config']}', expected '{config}'")
    return df


def read_selection(results_dir: Path) -> dict | None:
    """The frozen selection record, or None if no model has been selected yet."""
    path = results_dir / "final" / "selection_frozen.json"
    return json.loads(path.read_text()) if path.exists() else None


def model_roles(names: list[str], selection: dict | None) -> dict[str, str]:
    """'selection' for the models the frozen selection compared, 'bonus' for the rest."""
    if not selection or "models_compared" not in selection:
        return {n: "selection" for n in names}
    compared = set(selection["models_compared"])
    return {n: "selection" if n in compared else "bonus" for n in names}


def model_order(roles: dict[str, str]) -> list[str]:
    """Selection models first (registry order), then bonus models."""
    return ([n for n, r in roles.items() if r == "selection"]
            + [n for n, r in roles.items() if r == "bonus"])


def collect_results(results_dir: Path, names: list[str], partial: bool = False) -> pd.DataFrame:
    """Stack every (model, config) results file in the given model order."""
    rows, missing = [], []
    for model in names:
        for config, folder in CONFIG_FOLDERS.items():
            path = results_dir / folder / f"{model}_results.csv"
            if path.exists():
                rows.append(read_result(path, config))
            else:
                missing.append(str(path))
    if missing and not partial:
        raise FileNotFoundError("missing results (run the baseline/tune runners, "
                                f"or use --partial): {missing}")
    if not rows:
        raise FileNotFoundError(f"no results found under {results_dir}")
    return pd.concat(rows, ignore_index=True)


def add_gains(table: pd.DataFrame) -> pd.DataFrame:
    """Add tuned - baseline gains for validation F1 and CV F1, on the tuned rows."""
    out = table.copy()
    for col in ("val_f1", "cv_f1_mean"):
        base = out[out["config"] == "baseline"].set_index("model")[col]
        gain = out["model"].map(base)
        out[f"{col}_gain"] = np.where(out["config"] == "tuned", out[col] - gain, np.nan)
    return out


def order_columns(table: pd.DataFrame) -> pd.DataFrame:
    """Identity first, then validation, CV mean, CV SD, time, gains."""
    first = ["model", "role", "config", "feature_set"]
    val = [f"val_{m}" for m in METRICS]
    cv = [c for m in METRICS for c in (f"cv_{m}_mean", f"cv_{m}_sd")]
    last = ["fit_seconds", "val_f1_gain", "cv_f1_mean_gain"]
    rest = [c for c in table.columns if c not in first + val + cv + last]
    return table[first + val + cv + last + rest]


def printable(table: pd.DataFrame) -> pd.DataFrame:
    """Compact view for the console: CV as 'mean ± sd', validation as plain numbers."""
    view = table[["model", "role", "config"]].copy()
    for m in ("f1", "roc_auc", "pr_auc"):
        view[f"cv_{m}"] = [f"{a:.4f} ± {b:.4f}" for a, b in
                           zip(table[f"cv_{m}_mean"], table[f"cv_{m}_sd"])]
        view[f"val_{m}"] = table[f"val_{m}"].map("{:.4f}".format)
    view["fit_s"] = table["fit_seconds"].map("{:.1f}".format)
    return view


def tick_label(model: str, role: str, selected: str | None) -> str:
    """Model name on the x axis, marked when it is the selected or a bonus model."""
    label = model.replace("_", " ")
    if model == selected:
        return label + "\n(selected)"
    return label + "\n(bonus)" if role == "bonus" else label


def plot_f1(table: pd.DataFrame, path: Path, selected: str | None = None) -> Path:
    """Grouped bars: CV F1 mean ± SD per model and config, diamonds = validation F1."""
    models = list(dict.fromkeys(table["model"]))
    roles = dict(zip(table["model"], table["role"]))
    x = np.arange(len(models))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, config in enumerate(CONFIG_FOLDERS):
        part = table[table["config"] == config].set_index("model").reindex(models)
        pos = x + (i - 0.5) * (width + 0.02)
        ok = part["cv_f1_mean"].notna().to_numpy()
        ax.bar(pos[ok], part["cv_f1_mean"][ok], width, yerr=part["cv_f1_sd"][ok],
               color=COLORS[config], edgecolor="white", linewidth=2, label=f"{config} (CV mean ± SD)",
               error_kw={"ecolor": TEXT_2, "capsize": 3, "elinewidth": 1}, zorder=2)
        ax.scatter(pos[ok], part["val_f1"][ok], marker="D", s=30, color=TEXT, zorder=3,
                   label="validation F1" if i == 0 else None)
        for px, mean, sd, val in zip(pos[ok], part["cv_f1_mean"][ok], part["cv_f1_sd"][ok],
                                     part["val_f1"][ok]):
            top = max(mean + sd, val)
            ax.text(px, top + 0.02, f"{mean:.3f}", ha="center", va="bottom",
                    fontsize=8, color=TEXT)
    ax.axhline(TRIVIAL_F1, ls="--", lw=1, color=TEXT_2, zorder=1,
               label=f"always 'canceled' = {TRIVIAL_F1:.3f}")
    ax.set(ylim=(0, 1), ylabel="F1 of class 1 (canceled)",
           title="Baseline vs tuned F1 (bars: 5-fold CV on train, diamonds: validation)")
    ax.set_xticks(x, [tick_label(m, roles[m], selected) for m in models])
    for tick, m in zip(ax.get_xticklabels(), models):
        if m == selected:
            tick.set_fontweight("bold")
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda i: (labels[i].startswith(("validation", "always")), i))
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center",
              bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run(results_dir: Path = RESULTS_DIR, partial: bool = False) -> pd.DataFrame:
    """Build the comparison table, save it as CSV and save the F1 chart."""
    selection = read_selection(results_dir)
    roles = model_roles(list(MODEL_MODULES), selection)
    table = collect_results(results_dir, model_order(roles), partial)
    table.insert(1, "role", table["model"].map(roles))
    table = order_columns(add_gains(table)).round(4)
    out_dir = results_dir / "compare"
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "model_comparison.csv", index=False)
    plot_f1(table, out_dir / "f1_baseline_vs_tuned.png", selection["model"] if selection else None)
    return table


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Compare all classification models, baseline vs tuned.")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--partial", action="store_true", help="allow missing model/config files")
    args = ap.parse_args(argv)
    table = run(args.results_dir, args.partial)
    print(printable(table).to_string(index=False))
    print(f"\nSaved {args.results_dir / 'compare'}/model_comparison.csv and f1_baseline_vs_tuned.png")


if __name__ == "__main__":
    main()
