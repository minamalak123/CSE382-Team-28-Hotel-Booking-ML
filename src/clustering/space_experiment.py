"""Which clustering feature space? A controlled comparison of preprocessing choices.

Silhouette cannot compare two DIFFERENT feature spaces: each space has its own scale, so
a labelling usually scores best in the space it was fitted in. Every variant is therefore
also judged on measures that do not depend on the space:

  stability_ari  refit K-Means on 5 random 80 % subsets and compare with the full fit
                 (adjusted Rand index; 1 = the same clusters every time)
  flag_cluster   True if one cluster is made of the returning guests and nothing else,
                 i.e. the "segment" is one rare 0/1 column, not a booking pattern
  smallest_pct   size of the smallest cluster

K-Means is the probe (k searched 3..15 with 10 restarts, best silhouette among k whose
smallest cluster holds >= min_cluster_pct of the rows), Ward agglomerative is a second
check on the shared 5,000-row sample. Stability falls as k grows, so it is reported both
at each variant's own best k and at one FIXED k for all variants (stability_at_k5), which
is the like-for-like comparison. Purely unsupervised: IsCanceled is never touched.

Run:  python -m src.clustering.space_experiment     (~3 minutes)
Out:  outputs/clustering/space_experiment.csv
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

from src.clustering.common import OUT_DIR, eval_sample, load_cluster_data, settings
from src.clustering.algorithms import BASELINE_K
from src.clustering.tune import TUNING_N_INIT, stability
from src.features.preprocess import build_clustering_preprocessor

K_RANGE = range(3, 16)


def variants(numeric: list[str], categorical: list[str]) -> dict:
    """The compared spaces. 'final' is the space every clustering script uses."""
    base_cat = [c for c in categorical if c != "IsReturning"]
    final = dict(numeric=numeric, categorical=categorical)
    return {
        "previous: IsReturning numeric": dict(numeric=numeric + ["IsReturning"],
                                              categorical=base_cat),
        "final: IsReturning categorical": final,
        "final + DepositType (rejected, leakage)": dict(
            numeric=numeric, categorical=categorical + ["DepositType"]),
        "final, no one-hot weight (w=1)": {**final, "cat_weight": 1.0},
        "final, one-hot weight w=1.5": {**final, "cat_weight": 1.5},
        "final + PCA 90% variance": {**final, "pca_var": 0.90},
        "final + ADR capped at 99.5th pct": {**final, "cap_adr": True},
    }


def run_variant(train, v: dict, pos, seed: int, min_pct: float) -> dict:
    v = dict(v)
    num, cat, cap = v.pop("numeric"), v.pop("categorical"), v.pop("cap_adr", False)
    X = train[num + cat].copy()
    if cap:
        X["ADR"] = X["ADR"].clip(upper=train["ADR"].quantile(0.995))
    Z = build_clustering_preprocessor(num, cat, random_state=seed, **v).fit(X).transform(X)
    Ze = Z[pos]
    best = None
    for k in K_RANGE:
        lab = KMeans(k, n_init=TUNING_N_INIT, random_state=seed).fit(Z).labels_
        small = np.bincount(lab).min() / len(lab) * 100
        if small < min_pct:
            continue
        sil = silhouette_score(Ze, lab[pos])
        if best is None or sil > best["kmeans_silhouette"]:
            best = {"kmeans_k": k, "kmeans_silhouette": sil,
                    "kmeans_davies_bouldin": davies_bouldin_score(Ze, lab[pos]),
                    "smallest_pct": small, "_labels": lab}
    lab = best.pop("_labels")
    flag = train["IsReturning"].to_numpy()
    best["flag_cluster"] = bool(any(flag[lab == j].mean() > 0.95 for j in np.unique(lab)))
    best["stability_ari"] = stability("kmeans", {"n_clusters": best["kmeans_k"]}, Z, lab, seed)
    lab5 = KMeans(BASELINE_K, n_init=TUNING_N_INIT, random_state=seed).fit(Z).labels_
    best[f"stability_at_k{BASELINE_K}"] = stability("kmeans", {"n_clusters": BASELINE_K},
                                                     Z, lab5, seed)
    best[f"flag_cluster_at_k{BASELINE_K}"] = bool(
        any(flag[lab5 == j].mean() > 0.95 for j in np.unique(lab5)))
    ward = []
    for k in K_RANGE:
        lw = AgglomerativeClustering(k).fit(Ze).labels_
        if np.bincount(lw).min() / len(lw) * 100 >= min_pct:
            ward.append((silhouette_score(Ze, lw), k))
    best["ward_silhouette"], best["ward_k"] = max(ward) if ward else (np.nan, np.nan)
    return {"dims": Z.shape[1], "max_abs_value": float(np.abs(Z).max()), **best}


def main() -> None:
    warnings.simplefilter("ignore")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg, train, _, numeric, categorical = load_cluster_data()
    st = settings(cfg)
    pos = train.index.get_indexer(eval_sample(train, st["seed"], st["eval_sample_size"]).index)
    rows = []
    for name, v in variants(numeric, categorical).items():
        rows.append({"space": name, **run_variant(train, v, pos, st["seed"],
                                                   st["min_cluster_pct"])})
        print(pd.DataFrame(rows[-1:]).round(3).to_string(index=False, header=len(rows) == 1),
              flush=True)
    pd.DataFrame(rows).round(4).to_csv(OUT_DIR / "space_experiment.csv", index=False)
    print(f"Done -> {OUT_DIR}/space_experiment.csv")


if __name__ == "__main__":
    main()
