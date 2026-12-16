import time

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline

from src.clustering.algorithms import BASELINE_K
from src.clustering.tune import stability
from src.clustering.common import (ART_DIR, MIN_CLUSTER_PCT, OUT_DIR, SIL_SAMPLE, eval_sample,
                                   fit_preprocessor, load_cluster_data, plot_pca, profile,
                                   score, score_eval, settings, space_record)

K_RANGE = range(2, 16)


def search_k(Z_tr, Z_va, seed, sil_size: int = SIL_SAMPLE) -> pd.DataFrame:
    """Fit K-Means for every k on train; score train and the assigned validation rows."""
    rows = []
    for k in K_RANGE:
        t0 = time.time()
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z_tr)
        lab_va = km.predict(Z_va)
        s_tr = score(Z_tr, km.labels_, seed, sil_size)
        s_va = score(Z_va, lab_va, seed, sil_size)
        rows.append({
            "k": k,
            "inertia": km.inertia_,
            "silhouette_train": s_tr["silhouette"],
            "silhouette_val": s_va["silhouette"],
            "davies_bouldin_train": s_tr["davies_bouldin"],
            "davies_bouldin_val": s_va["davies_bouldin"],
            "smallest_cluster_pct": s_tr["smallest_cluster_pct"],
            "fit_seconds": time.time() - t0,
        })
        r = rows[-1]
        print(f"  k={k:2d}  sil tr/va={r['silhouette_train']:.3f}/{r['silhouette_val']:.3f}  "
              f"DB tr/va={r['davies_bouldin_train']:.3f}/{r['davies_bouldin_val']:.3f}  "
              f"smallest={r['smallest_cluster_pct']:.1f}%")
    return pd.DataFrame(rows).round(4)


def pick_k(res: pd.DataFrame, min_pct: float = MIN_CLUSTER_PCT) -> int:
    """Best train silhouette among k >= 3 with no cluster under min_pct (%).
    (k = 2 only splits repeat guests from everyone else - true but useless.)"""
    ok = res[(res["k"] >= 3) & (res["smallest_cluster_pct"] >= min_pct)]
    return int(ok.loc[ok["silhouette_train"].idxmax(), "k"]) if len(ok) else 4


def plot_k_search(res: pd.DataFrame, k_final: int):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(res["k"], res["inertia"], marker="o")
    axes[0].set_title("Elbow: inertia (lower = tighter)")
    for split in ("train", "val"):
        axes[1].plot(res["k"], res[f"silhouette_{split}"], marker="o", label=split)
        axes[2].plot(res["k"], res[f"davies_bouldin_{split}"], marker="o", label=split)
    axes[1].set_title("Silhouette (higher = better)")
    axes[2].set_title("Davies-Bouldin (lower = better)")
    for ax in axes:
        ax.axvline(k_final, ls="--", c="grey", label=f"baseline k = {k_final} (untuned)")
        ax.set_xlabel("k")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT_DIR / "01_k_search.png", dpi=150); plt.close(fig)


def main(k_final: int | None = None):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(exist_ok=True)

    print("1) load -> clean -> engineer -> team split")
    cfg, train, val, numeric, categorical = load_cluster_data()
    st = settings(cfg)
    seed = st["seed"]
    print(f"2) features: {numeric} + {categorical}")

    pre, Z_tr, Z_va = fit_preprocessor(train, val, numeric, categorical, st)   # fitted ONCE

    print("3) search k (unsupervised metrics only)")
    res = search_k(Z_tr, Z_va, seed, st["silhouette_sample_size"])
    if k_final is None:
        # The BASELINE is untuned by definition: the textbook default k = 5. The k
        # search above is exploration (elbow / silhouette / Davies-Bouldin curves for
        # the report); choosing k is the job of tune.py, not of the baseline.
        k_final = BASELINE_K
    res.to_csv(OUT_DIR / "k_search.csv", index=False)
    plot_k_search(res, k_final)

    print(f"4) final K-Means, k={k_final}")
    t0 = time.time()
    km = KMeans(n_clusters=k_final, n_init=10, random_state=seed).fit(Z_tr)
    fit_seconds = time.time() - t0
    # Deployable model = the SAME fitted preprocessor + K-Means (no second fit).
    model = Pipeline([("pre", pre), ("kmeans", km)])
    joblib.dump(model, ART_DIR / "kmeans_baseline.joblib")

    labels = km.labels_
    stab = stability("kmeans", {"n_clusters": k_final, "n_init": 10}, Z_tr, labels, seed)
    plot_pca(Z_tr, labels, seed, OUT_DIR / "02_pca_clusters.png")
    prof = profile(train, labels, numeric, categorical)
    prof.to_csv(OUT_DIR / "cluster_profiles.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(prof)

    print(f"5) score on the shared evaluation sample ({st['eval_sample_size']:,} train rows)")
    ev = eval_sample(train, seed, st["eval_sample_size"])
    m = score_eval(pre.transform(ev[numeric + categorical]),
                   km.predict(pre.transform(ev[numeric + categorical])))
    row = {"algorithm": "kmeans", "config": "baseline",
           "params": f"n_clusters={k_final}, n_init=10, init=k-means++", **m,
           "stability_ari": stab, "fit_seconds": fit_seconds, **space_record(pre, st)}
    pd.DataFrame([row]).round(4).to_csv(OUT_DIR / "kmeans_baseline_eval.csv", index=False)
    print("   " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                            for k, v in m.items()))
    print(f"Done -> {OUT_DIR}/ and {ART_DIR}/kmeans_baseline.joblib")


if __name__ == "__main__":
    main()
