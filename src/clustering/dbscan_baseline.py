import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline

from src.clustering.algorithms import (DBSCAN_KNEE_EPS, MIN_SAMPLES_PER_DIM, describe,
                                       make_model, min_samples_for)
from src.clustering.tune import stability
from src.clustering.common import (ART_DIR, OUT_DIR, eval_sample, fit_preprocessor,
                                   load_cluster_data, plot_pca, profile, score, settings,
                                   space_record)

NAME = "dbscan"


def k_distances(Z, min_samples: int) -> np.ndarray:
    """Sorted distance from every row to its min_samples-th nearest neighbour.
    Flat where the data is dense, rising steeply where it thins out."""
    distances, _ = NearestNeighbors(n_neighbors=min_samples, n_jobs=-1).fit(Z).kneighbors(Z)
    return np.sort(distances[:, -1])


def knee(curve: np.ndarray) -> tuple[int, float]:
    """The elbow of a sorted curve: the point furthest from the straight line joining
    its first and last point. Returns (index, value)."""
    x = np.linspace(0.0, 1.0, len(curve))
    span = curve[-1] - curve[0]
    y = (curve - curve[0]) / span if span else np.zeros_like(curve)
    i = int(np.abs(y - x).argmax())          # perpendicular distance, up to a constant
    return i, float(curve[i])


def plot_k_distance(curve: np.ndarray, i: int, eps: float, min_samples: int, path) -> None:
    """The curve that justifies eps. Everything left of the knee is dense; the steep
    right-hand tail is the sparse rows DBSCAN will call noise."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(np.arange(len(curve)), curve, lw=1.5)
    ax.plot([0, len(curve) - 1], [curve[0], curve[-1]], ls=":", c="grey",
            label="line from first to last point")
    ax.axhline(eps, ls="--", c="tab:red", label=f"knee: eps = {eps:.3f}")
    ax.axvline(i, ls="--", c="tab:red", alpha=0.4)
    ax.set_xlabel(f"bookings, sorted by distance to their {min_samples}th nearest neighbour")
    ax.set_ylabel(f"{min_samples}th nearest-neighbour distance")
    ax.set_title("DBSCAN k-distance curve: choosing eps")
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

    # Both parameters are derived from THIS space, never read from a stored number:
    # min_samples from its dimensionality, then eps from the knee at that min_samples.
    min_samples = min_samples_for(Z_tr.shape[1])
    print(f"3) k-distance curve (min_samples = {MIN_SAMPLES_PER_DIM} x "
          f"{Z_tr.shape[1]} dimensions = {min_samples})")
    curve = k_distances(Z_tr, min_samples)
    i, eps = knee(curve)
    print(f"   knee at row {i:,} of {len(curve):,} ({i / len(curve) * 100:.1f}th percentile)"
          f" -> eps = {eps:.4f}")
    if abs(eps - DBSCAN_KNEE_EPS) > 0.05:
        print(f"   NOTE: make_model's fallback DBSCAN_KNEE_EPS = {DBSCAN_KNEE_EPS} no longer "
              f"matches this space (eps = {eps:.2f}); this run uses the derived value. "
              "Refresh the fallback in algorithms.py when convenient.")
    plot_k_distance(curve, i, eps, min_samples, OUT_DIR / "07_dbscan_k_distance.png")

    params = {"eps": round(eps, 2), "min_samples": min_samples}
    print(f"4) fit baseline DBSCAN ({describe(NAME, **params)})")
    t0 = time.time()
    model = make_model(NAME, seed, **params).fit(Z_tr)
    fit_seconds = time.time() - t0
    labels = model.labels_
    stab = stability(NAME, params, Z_tr, labels, seed)
    metrics = score(Z_tr, labels, seed, st["silhouette_sample_size"])
    print(f"   {metrics['n_clusters']} clusters, {metrics['noise_pct']:.2f}% noise, "
          f"largest holds {metrics['largest_cluster_pct']:.1f}% of bookings")
    if metrics["largest_cluster_pct"] > 80:
        print("   NOTE: one cluster dominates - the textbook heuristic does not give a "
              "usable segmentation on this data; see the tuned run")

    joblib.dump(Pipeline([("pre", pre), (NAME, model)]), ART_DIR / "dbscan_baseline.joblib")

    print("5) figures and cluster profiles (cluster -1 = noise)")
    plot_pca(Z_tr, labels, seed, OUT_DIR / "08_dbscan_pca_clusters.png",
             title=f"DBSCAN clusters (train, eps={eps:.2f}, min_samples={min_samples}) "
                   "in PCA 2-D space; -1 = noise")
    prof = profile(train, labels, numeric, categorical)
    prof.to_csv(OUT_DIR / "cluster_profiles_dbscan.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(prof.head(12))

    print(f"6) score on the shared evaluation sample ({st['eval_sample_size']:,} train rows)")
    ev = eval_sample(train, seed, st["eval_sample_size"])
    pos = train.index.get_indexer(ev.index)        # no predict(): reuse the fitted labels
    row = {"algorithm": NAME, "config": "baseline", "params": describe(NAME, **params),
           **score(Z_tr[pos], labels[pos], seed, st["eval_sample_size"]),
           "stability_ari": stab, "fit_seconds": round(fit_seconds, 4),
           **space_record(pre, st)}
    pd.DataFrame([row]).round(4).to_csv(OUT_DIR / "dbscan_baseline_eval.csv", index=False)
    print("   " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                            for k, v in row.items() if k not in ("algorithm", "config", "params")))
    print(f"Done -> {OUT_DIR}/ and {ART_DIR}/dbscan_baseline.joblib")


if __name__ == "__main__":
    main()