"""Agglomerative (hierarchical) clustering baseline: Ward linkage, k = 5.

Why a sample: agglomerative clustering stores every pairwise distance, so its memory
grows with n^2. The ~47,000 train rows would need about 9 GB just for the distance
matrix, so the model is fitted on the SHARED evaluation sample (5,000 fixed-seed train
rows, see common.eval_sample). That is the same set of rows K-Means and GMM are scored
on, so all algorithms stay directly comparable.

Agglomerative has no predict(). To label the remaining train rows (for the PCA plot and
the cluster profiles) and to give the saved model a predict() for the app, every row is
given the cluster whose centre is nearest. This matches what Ward optimises (compact,
low-variance groups), so it is the natural way to extend a Ward solution.
"""
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import Pipeline

from src.clustering.algorithms import BASELINE, describe, make_model
from src.clustering.tune import stability
from src.clustering.common import (ART_DIR, OUT_DIR, eval_sample, fit_preprocessor,
                                   load_cluster_data, plot_pca, profile, score_eval, settings,
                                   space_record)

NAME = "agglomerative"


def extender(Z_fit, labels) -> NearestCentroid:
    """Nearest-centre classifier built from a fitted hierarchical solution. Used to give
    labels to rows the hierarchy never saw (rest of train, val, new bookings)."""
    with warnings.catch_warnings():
        # a one-hot column that is constant inside a cluster triggers a harmless warning
        warnings.simplefilter("ignore", UserWarning)
        return NearestCentroid().fit(Z_fit, labels)


def plot_dendrogram(Z, k: int, path, method: str = "ward") -> None:
    """Dendrogram of the fitted sample. Only the last 40 merges are drawn (each leaf is a
    small group, its size in brackets), otherwise 5,000 leaves are unreadable. The dashed
    line is the height where the tree is cut into k clusters."""
    L = linkage(Z, method=method)
    # cutting between merge n-k and n-k+1 leaves exactly k clusters
    cut = (L[-k, 2] + L[-k + 1, 2]) / 2
    fig, ax = plt.subplots(figsize=(11, 5))
    dendrogram(L, truncate_mode="lastp", p=40, show_contracted=True,
               color_threshold=cut, above_threshold_color="grey", ax=ax)
    ax.axhline(cut, ls="--", c="black", lw=1, label=f"cut -> {k} clusters")
    ax.set_xlabel("bookings (number in brackets = rows merged into that leaf)")
    ax.set_ylabel(f"{method} merge distance")
    ax.set_title(f"Agglomerative clustering dendrogram ({method} linkage, "
                 f"{len(Z):,}-row sample, last 40 merges)")
    ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(exist_ok=True)

    print("1) load -> clean -> engineer -> team split")
    cfg, train, val, numeric, categorical = load_cluster_data()
    st = settings(cfg)
    seed = st["seed"]
    k = BASELINE[NAME]["n_clusters"]

    pre, Z_tr, _ = fit_preprocessor(train, val, numeric, categorical, st)
    ev = eval_sample(train, seed, st["eval_sample_size"])
    Z_ev = pre.transform(ev[numeric + categorical])
    print(f"2) preprocessor fitted on {Z_tr.shape[0]:,} train rows; hierarchy fitted on the "
          f"shared {Z_ev.shape[0]:,}-row sample x {Z_ev.shape[1]} dimensions")

    print(f"3) fit baseline agglomerative ({describe(NAME)})")
    t0 = time.time()
    model = make_model(NAME, seed).fit(Z_ev)
    fit_seconds = time.time() - t0
    lab_ev = model.labels_
    print(f"   fitted in {fit_seconds:.2f}s")

    nc = extender(Z_ev, lab_ev)
    stab = stability(NAME, {}, Z_ev, model.labels_, seed)
    labels = nc.predict(Z_tr)
    agree = float((labels[train.index.get_indexer(ev.index)] == lab_ev).mean() * 100)
    print(f"   nearest-centre extension reproduces {agree:.1f}% of the sample's own labels")

    # saved pipeline: preprocessor -> nearest centre of the Ward clusters (has predict())
    joblib.dump(Pipeline([("pre", pre), ("agglomerative", nc)]),
                ART_DIR / "agglomerative_baseline.joblib")

    print("4) figures and cluster profiles")
    plot_dendrogram(Z_ev, k, OUT_DIR / "10_agglomerative_dendrogram.png",
                    method=BASELINE[NAME]["linkage"])
    plot_pca(Z_tr, labels, seed, OUT_DIR / "11_agglomerative_pca_clusters.png",
             title=f"Agglomerative clusters (train, Ward, k={k}) in PCA 2-D space")
    prof = profile(train, labels, numeric, categorical)
    prof.to_csv(OUT_DIR / "cluster_profiles_agglomerative.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(prof)

    print(f"5) score on the shared evaluation sample ({len(ev):,} train rows)")
    row = {"algorithm": NAME, "config": "baseline", "params": describe(NAME),
           **score_eval(Z_ev, lab_ev), "extension_agreement_pct": agree,
           "stability_ari": stab, "fit_seconds": fit_seconds, **space_record(pre, st)}
    pd.DataFrame([row]).round(4).to_csv(OUT_DIR / "agglomerative_baseline_eval.csv",
                                        index=False)
    print("   " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                            for k, v in row.items() if k not in ("algorithm", "config", "params")))

    print(f"Done -> {OUT_DIR}/ and {ART_DIR}/agglomerative_baseline.joblib")


if __name__ == "__main__":
    main()
