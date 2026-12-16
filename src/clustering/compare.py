"""Baseline vs tuned comparison of every clustering algorithm, in one table and one figure.

Reads the *_baseline_eval.csv / *_tuned_eval.csv rows the baseline scripts and tune.py
write (all scored on the same 5,000-row evaluation sample, in the same feature space) and
puts them side by side. Nothing is refitted: this is the view the application shows.

Run:  python -m src.clustering.compare
Out:  outputs/clustering/comparison.csv, outputs/clustering/15_comparison.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.clustering.algorithms import ALGORITHMS
from src.clustering.common import OUT_DIR

COLUMNS = ["algorithm", "config", "params", "n_clusters", "silhouette",
           "silhouette_x_coverage", "davies_bouldin", "calinski_harabasz", "noise_pct",
           "smallest_cluster_pct", "largest_cluster_pct", "stability_ari", "fit_seconds",
           "space_dims", "onehot_weight", "onehot_drop_first"]

# what each algorithm is ranked on (mirrors tune.CRITERION, kept here as plain text)
RANKED_ON = {"kmeans": "silhouette", "gmm": "silhouette", "agglomerative": "silhouette",
             "dbscan": "silhouette x coverage", "hdbscan": "silhouette x coverage"}


def comparison_table(out_dir: Path = OUT_DIR) -> pd.DataFrame:
    """One row per algorithm x {baseline, tuned}; missing files are skipped, so the table
    also works part-way through a run."""
    rows = []
    for name in ALGORITHMS:
        for config in ("baseline", "tuned"):
            path = out_dir / f"{name}_{config}_eval.csv"
            if path.exists():
                rows.append(pd.read_csv(path).iloc[0])
    if not rows:
        raise FileNotFoundError(f"no *_eval.csv files in {out_dir}; run the baselines and "
                                "tune.py first")
    df = pd.DataFrame(rows).reset_index(drop=True)
    df["ranked_on"] = df["algorithm"].map(RANKED_ON)
    keep = [c for c in COLUMNS if c in df.columns] + ["ranked_on"]
    return df[keep]


def plot_comparison(df: pd.DataFrame, path: Path) -> None:
    """Baseline vs tuned for each algorithm: silhouette x coverage (the score every
    algorithm can be read on - for algorithms with no noise it equals the silhouette)
    and stability."""
    names = [a for a in ALGORITHMS if a in set(df["algorithm"])]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    panels = [("silhouette_x_coverage", "silhouette x share clustered (higher = better)"),
              ("stability_ari", "stability: mean ARI over 80 % refits (1 = identical)")]
    for ax, (col, label) in zip(axes, panels):
        for j, (config, hatch) in enumerate((("baseline", "//"), ("tuned", ""))):
            vals = [df[(df.algorithm == a) & (df.config == config)][col].squeeze()
                    if col in df and ((df.algorithm == a) & (df.config == config)).any()
                    else np.nan for a in names]
            vals = [float(v) if np.isscalar(v) else np.nan for v in vals]
            bars = ax.bar(x + (j - 0.5) * 0.38, vals, width=0.38, label=config,
                          color="tab:blue" if config == "tuned" else "white",
                          edgecolor="tab:blue", hatch=hatch)
            for b, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v),
                                ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, names); ax.set_ylabel(label); ax.legend(fontsize=8)
    axes[1].set_ylim(0, 1.08)
    fig.suptitle("Clustering: baseline vs tuned on the shared 5,000-row evaluation sample")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main() -> None:
    df = comparison_table()
    df.round(4).to_csv(OUT_DIR / "comparison.csv", index=False)
    plot_comparison(df, OUT_DIR / "15_comparison.png")
    show = ["algorithm", "config", "n_clusters", "silhouette", "silhouette_x_coverage",
            "davies_bouldin", "noise_pct", "smallest_cluster_pct", "stability_ari"]
    with pd.option_context("display.width", 200):
        print(df[[c for c in show if c in df]].round(3).to_string(index=False))
    print(f"Done -> {OUT_DIR}/comparison.csv and {OUT_DIR}/15_comparison.png")


if __name__ == "__main__":
    main()
