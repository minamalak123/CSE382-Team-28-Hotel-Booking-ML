from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from src.clustering.agglomerative_baseline import extender
from src.clustering.algorithms import (HDBSCAN_MIN_CLUSTER_SIZE, describe, make_model,
                                       min_samples_for)
from src.clustering.common import (eval_sample, fit_preprocessor, load_cluster_data,
                                   score_eval, settings)
from src.clustering.dbscan_baseline import k_distances, knee
from src.features.dim_reduction import components_for

OUT = Path("outputs/dimred")
TASK = "clustering"
ALGORITHMS = ("kmeans", "gmm", "agglomerative", "dbscan", "hdbscan")
SHARES = (0.90, 0.95)          # the two reduced spaces, as shares of train variance
MIN_SAMPLES_PER_DIM = 2        # DBSCAN rule of thumb: min_samples = 2 x dimensions



def variance_table(Z_train: np.ndarray, seed: int) -> pd.DataFrame:
    pca = PCA(svd_solver="full", random_state=seed).fit(Z_train)
    ratio = pca.explained_variance_ratio_
    return pd.DataFrame({"component": np.arange(1, len(ratio) + 1),
                         "explained_variance_ratio": ratio,
                         "cumulative": np.cumsum(ratio)})


def plot_variance(table: pd.DataFrame, marks: dict[float, int], path: Path) -> None:
    cum = table["cumulative"].to_numpy() * 100
    x = table["component"].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x, cum, marker="o", ms=4, color="tab:blue")
    ax.bar(x, table["explained_variance_ratio"] * 100, color="tab:blue", alpha=0.25,
           label="per component")
    for share, k in marks.items():
        ax.axhline(share * 100, ls="--", c="grey", lw=0.8)
        ax.axvline(k, ls=":", c="grey", lw=0.8)
        ax.annotate(f"{share:.0%} -> {k} PCs", (k, share * 100),
                    textcoords="offset points", xytext=(6, -14), fontsize=9)
    ax.axhline(cum[1], ls="-.", c="tab:red", lw=0.9)
    ax.annotate(f"2 PCs = {cum[1]:.1f}% (all the cluster figures show)", (2, cum[1]),
                textcoords="offset points", xytext=(8, 6), fontsize=9, color="tab:red")
    ax.set(xlabel="principal components", ylabel="explained variance (%)", ylim=(0, 105),
           title=f"PCA on the clustering space ({len(x)} dims, fit on TRAIN only)")
    ax.legend(loc="center right", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def make_spaces(Z_train: np.ndarray, table: pd.DataFrame, seed: int) -> dict:
    spaces = {"none": (Z_train, Z_train.shape[1], 100.0)}
    for share in SHARES:
        k = components_for(table, share)
        pca = PCA(n_components=k, svd_solver="full", random_state=seed).fit(Z_train)
        spaces[f"pca{int(share * 100)}"] = (
            pca.transform(Z_train), k, float(pca.explained_variance_ratio_.sum() * 100))
    return spaces


def fit_labels(name: str, Z: np.ndarray, pos: np.ndarray, seed: int) -> tuple:
    t0 = time.perf_counter()
    if name == "dbscan":
        ms = min_samples_for(Z.shape[1])
        _, eps = knee(k_distances(Z, ms))
        labels = make_model(name, seed, eps=float(eps), min_samples=ms).fit_predict(Z)
        params = f"eps={eps:.3f} (knee), min_samples={ms}"
    elif name == "hdbscan":
        ms = min_samples_for(Z.shape[1])          # 2 x dims of THIS space, like DBSCAN
        # the baseline 1,000 rows; capped at 5 % of the rows so tiny inputs still cluster
        mcs = min(HDBSCAN_MIN_CLUSTER_SIZE, max(5, len(Z) // 20))
        labels = make_model(name, seed, min_samples=ms, min_cluster_size=mcs).fit_predict(Z)
        params = describe(name, min_samples=ms, min_cluster_size=mcs)
    elif name == "agglomerative":
        Z_ev = Z[pos]
        lab_ev = make_model(name, seed).fit_predict(Z_ev)
        labels = extender(Z_ev, lab_ev).predict(Z)
        # the sampled rows keep their real hierarchy labels (as in agglomerative_baseline);
        # only the rows outside the sample get the nearest cluster centre
        labels[pos] = lab_ev
        params = describe(name) + f", fitted on {len(pos):,} sampled rows"
    else:
        labels = make_model(name, seed).fit_predict(Z)
        params = describe(name)
    return labels, params, time.perf_counter() - t0


def cancel_spread_pp(labels: np.ndarray, is_canceled: np.ndarray) -> float:
    labels = np.asarray(labels)
    rates = [is_canceled[labels == c].mean() for c in np.unique(labels) if c >= 0]
    return float((max(rates) - min(rates)) * 100) if len(rates) > 1 else float("nan")


def compare(Z_train, pos, is_canceled, seed) -> tuple[pd.DataFrame, pd.DataFrame]:
    table = variance_table(Z_train, seed)
    spaces = make_spaces(Z_train, table, seed)
    rows, reference = [], {}
    for name in ALGORITHMS:
        for tag, (Z, n_dims, kept) in spaces.items():
            labels, params, secs = fit_labels(name, Z, pos, seed)
            own = score_eval(Z[pos], labels[pos])              # in its own space
            full = score_eval(Z_train[pos], labels[pos])       # in the common space
            if tag == "none":
                reference[name] = labels
            rows.append({
                "algorithm": name, "features": tag, "n_model_inputs": n_dims,
                "variance_kept_pct": round(kept, 2), "params": params,
                "n_clusters": own["n_clusters"], "noise_pct": own["noise_pct"],
                "smallest_cluster_pct": own["smallest_cluster_pct"],
                "largest_cluster_pct": own["largest_cluster_pct"],
                "silhouette_own": own["silhouette"], "davies_bouldin_own": own["davies_bouldin"],
                "calinski_harabasz_own": own["calinski_harabasz"],
                "silhouette_full": full["silhouette"],
                "davies_bouldin_full": full["davies_bouldin"],
                "calinski_harabasz_full": full["calinski_harabasz"],
                # ARI counts DBSCAN's noise (-1) as one more group, so a run that
                # discards different rows scores lower - which is the honest reading.
                "ari_vs_none": adjusted_rand_score(reference[name], labels),
                "cancel_spread_pp_profile_only": cancel_spread_pp(labels, is_canceled),
                "fit_seconds": round(secs, 4),
            })
            print(f"  {name:14s} {tag:6s} {n_dims:3d} dims  "
                  f"sil_own={own['silhouette']:.4f} sil_full={full['silhouette']:.4f} "
                  f"ARI={rows[-1]['ari_vs_none']:.4f} k={own['n_clusters']}")
    return pd.DataFrame(rows), table


def main(cfg: dict | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("1) load -> clean -> engineer -> team split")
    cfg, train, val, numeric, categorical = load_cluster_data(cfg)
    st = settings(cfg)
    seed = st["seed"]
    if st["pca_var"] is not None:
        raise RuntimeError(
            "clustering.pca_var is set in config.yaml, so the preprocessor already "
            "reduces the data. This experiment would then compare PCA with PCA. Set "
            "pca_var: null and re-run.")
    pre, Z_tr, _ = fit_preprocessor(train, val, numeric, categorical, st)
    ev = eval_sample(train, seed, st["eval_sample_size"])
    pos = train.index.get_indexer(ev.index)

    print("2) PCA on the clustering space (fit on TRAIN only)")
    res, table = compare(Z_tr, pos, train["IsCanceled"].to_numpy(), seed)
    marks = {s: components_for(table, s) for s in SHARES}
    table.round(6).to_csv(OUT / f"pca_variance_{TASK}.csv", index=False)
    plot_variance(table, marks, OUT / f"pca_variance_{TASK}.png")
    for s, k in marks.items():
        print(f"   {s:.0%} of train variance needs {k} of {len(table)} components")

    res.round(4).to_csv(OUT / f"dimred_comparison_{TASK}.csv", index=False)
    cols = ["algorithm", "features", "n_model_inputs", "variance_kept_pct", "n_clusters",
            "silhouette_own", "silhouette_full", "davies_bouldin_full", "ari_vs_none",
            "cancel_spread_pp_profile_only"]
    with pd.option_context("display.width", 200):
        print("\n" + res[cols].round(4).to_string(index=False))
    print(f"\nDone -> {OUT}/pca_variance_{TASK}.csv|.png and "
          f"{OUT}/dimred_comparison_{TASK}.csv")


if __name__ == "__main__":
    main()