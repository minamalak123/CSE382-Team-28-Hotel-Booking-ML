"""HDBSCAN baseline: min_cluster_size = 1000 (~2 % of train), min_samples = 2 x dims.

HDBSCAN is DBSCAN without a single global eps. It builds the whole density hierarchy
and keeps the clusters that stay stable across many density levels, so dense and sparse
groups can both be found. Rows that never settle into a stable cluster are noise (-1).

Like DBSCAN it is fitted on all train rows, has no predict(), and the shared evaluation
rows read their labels back out by position. It also gives each row a membership
strength (probabilities_, 0..1): how firmly the row belongs to its cluster.
"""
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.clustering.algorithms import (HDBSCAN_MIN_CLUSTER_SIZE, describe, make_model,
                                       min_samples_for)
from src.clustering.tune import stability
from src.clustering.common import (ART_DIR, OUT_DIR, eval_sample, fit_preprocessor,
                                   load_cluster_data, plot_pca, profile, score, settings,
                                   space_record)

NAME = "hdbscan"


def hdbscan_extras(model) -> dict:
    """Membership strength of the clustered rows (noise rows have strength 0)."""
    strength = model.probabilities_[model.labels_ >= 0]
    return {
        "mean_membership": float(strength.mean()) if strength.size else float("nan"),
        "weak_member_pct": float((strength < 0.5).mean() * 100) if strength.size else 0.0,
    }


def plot_membership(model, path) -> None:
    """Histogram of membership strength for clustered rows. Mass near 1 means rows sit
    in the dense core of their cluster; mass near 0 means they barely made it in."""
    strength = model.probabilities_[model.labels_ >= 0]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(strength, bins=40, color="tab:purple", alpha=0.8)
    ax.axvline(0.5, ls="--", c="grey", lw=1, label="0.5")
    ax.set_xlabel("membership strength (probabilities_)")
    ax.set_ylabel("bookings")
    ax.set_title(f"HDBSCAN membership strength (clustered rows; "
                 f"{(model.labels_ < 0).mean() * 100:.1f}% noise not shown)")
    ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(exist_ok=True)

    print("1) load -> clean -> engineer -> team split")
    cfg, train, val, numeric, categorical = load_cluster_data()
    st = settings(cfg)
    seed = st["seed"]
    pre, Z_tr, _ = fit_preprocessor(train, val, numeric, categorical, st)
    print(f"2) {Z_tr.shape[0]:,} train rows x {Z_tr.shape[1]} dimensions")

    # derived from THIS space, like the DBSCAN baseline: never a stale stored number
    params = {"min_cluster_size": HDBSCAN_MIN_CLUSTER_SIZE,
              "min_samples": min_samples_for(Z_tr.shape[1])}
    print(f"3) fit baseline HDBSCAN ({describe(NAME, **params)})")
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        model = make_model(NAME, seed, **params).fit(Z_tr)
    fit_seconds = time.time() - t0
    labels = model.labels_
    stab = stability(NAME, params, Z_tr, labels, seed)
    metrics = score(Z_tr, labels, seed, st["silhouette_sample_size"])
    extras = hdbscan_extras(model)
    print(f"   fitted in {fit_seconds:.1f}s: {metrics['n_clusters']} clusters, "
          f"{metrics['noise_pct']:.2f}% noise, largest holds "
          f"{metrics['largest_cluster_pct']:.1f}% of bookings, mean membership "
          f"{extras['mean_membership']:.3f}")

    joblib.dump(Pipeline([("pre", pre), (NAME, model)]), ART_DIR / "hdbscan_baseline.joblib")

    print("4) figures and cluster profiles (cluster -1 = noise)")
    plot_pca(Z_tr, labels, seed, OUT_DIR / "12_hdbscan_pca_clusters.png",
             title=f"HDBSCAN clusters (train, {describe(NAME, **params)}) in PCA 2-D space; -1 = noise")
    plot_membership(model, OUT_DIR / "13_hdbscan_membership.png")
    prof = profile(train, labels, numeric, categorical)
    prof.to_csv(OUT_DIR / "cluster_profiles_hdbscan.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(prof.head(12))

    print(f"5) score on the shared evaluation sample ({st['eval_sample_size']:,} train rows)")
    ev = eval_sample(train, seed, st["eval_sample_size"])
    pos = train.index.get_indexer(ev.index)        # no predict(): reuse the fitted labels
    row = {"algorithm": NAME, "config": "baseline", "params": describe(NAME, **params),
           **score(Z_tr[pos], labels[pos], seed, st["eval_sample_size"]),
           **extras, "stability_ari": stab, "fit_seconds": round(fit_seconds, 4),
           **space_record(pre, st)}
    pd.DataFrame([row]).round(4).to_csv(OUT_DIR / "hdbscan_baseline_eval.csv", index=False)
    print("   " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                            for k, v in row.items() if k not in ("algorithm", "config", "params")))
    print(f"Done -> {OUT_DIR}/ and {ART_DIR}/hdbscan_baseline.joblib")


if __name__ == "__main__":
    main()
