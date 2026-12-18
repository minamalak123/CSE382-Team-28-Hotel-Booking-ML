from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: save files, never open windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline

from src.data.eda import CONFIG_PATH, load_config, load_h2
from src.data.split import clean_rows, load_split
from src.features.feature_lists import add_engineered_features, get_feature_lists
from src.features.preprocess import (CLUSTER_CAT_WEIGHT, CLUSTER_DROP_FIRST,
                                     CLUSTER_MIN_FREQ, CLUSTER_PCA_VAR,
                                     build_clustering_preprocessor)

OUT_DIR = Path("outputs/clustering")
ART_DIR = Path("artifacts")
SIL_SAMPLE = 10_000      # silhouette costs O(n^2); a fixed-seed sample keeps it fast
MIN_CLUSTER_PCT = 2.0    # a "segment" smaller than this is a niche, not a customer group
EVAL_SAMPLE = 5_000      # shared rows on which every algorithm is compared


def settings(cfg: dict) -> dict:
    """Clustering settings from config.yaml, falling back to the defaults above."""
    c = cfg.get("clustering", {}) or {}
    return {
        "seed": cfg["project"]["random_seed"],
        "min_cluster_pct": float(c.get("min_cluster_pct", MIN_CLUSTER_PCT)),
        # agglomerative only: reject 'one giant cluster + specks' solutions
        "max_largest_pct": float(c.get("max_largest_pct", 80.0)),
        "silhouette_sample_size": int(c.get("silhouette_sample_size", SIL_SAMPLE)),
        "eval_sample_size": int(c.get("eval_sample_size", EVAL_SAMPLE)),
        # DBSCAN-only limits (see config.yaml for why they replace min_cluster_pct)
        "dbscan_max_noise_pct": float(c.get("dbscan_max_noise_pct", 30.0)),
        "dbscan_max_clusters": int(c.get("dbscan_max_clusters", 20)),
        "dbscan_max_largest_pct": float(c.get("dbscan_max_largest_pct", 80.0)),
        # feature-space knobs; see src.features.preprocess for what each one does
        **_space_settings(c),
    }


def _space_settings(c: dict) -> dict:
    """Parse the feature-space options. 'categorical_weight' stays the string "auto"
    or becomes a float; 'pca_var' stays None (YAML null) or becomes a float."""
    w = c.get("categorical_weight", CLUSTER_CAT_WEIGHT)
    pv = c.get("pca_var", CLUSTER_PCA_VAR)
    return {
        "categorical_weight": w if isinstance(w, str) else float(w),
        "onehot_min_frequency": float(c.get("onehot_min_frequency", CLUSTER_MIN_FREQ)),
        "onehot_drop_first": bool(c.get("onehot_drop_first", CLUSTER_DROP_FIRST)),
        "pca_var": None if pv is None else float(pv),
    }


#  data
def clustering_filter(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Drop rows that are not a real paid stay (0 nights or ADR <= 0). They would
    otherwise form artificial clusters of their own."""
    bad = (df["TotalNights"] <= 0) | (df["ADR"] <= 0)
    print(f"  {name:5s}: dropped {int(bad.sum()):5d} rows (0 nights or ADR <= 0), "
          f"kept {int((~bad).sum()):,}")
    return df[~bad]


def load_cluster_data(cfg: dict | None = None):
    """Return (cfg, train, val, numeric, categorical).
    train/val: cleaned, engineered, filtered rows of the saved twin-aware split.
    The test split is never loaded by clustering."""
    cfg = cfg or load_config(CONFIG_PATH)
    df = add_engineered_features(
        clean_rows(load_h2(Path(cfg["paths"]["raw_data"])), cfg["data"]["max_valid_adr"]))
    train, val, _ = load_split(df)
    train = clustering_filter(train, "train")
    val = clustering_filter(val, "val")

    fl = get_feature_lists("clustering")
    numeric, categorical = fl["numeric"], fl["categorical"]
    assert "IsCanceled" not in numeric + categorical, "clustering must stay unsupervised"
    return cfg, train, val, numeric, categorical


#  preprocessing
def build_preprocessor(
    numeric,
    categorical,
    pca_var: float | None = CLUSTER_PCA_VAR,
    cat_weight: float | str = CLUSTER_CAT_WEIGHT,
    drop_first: bool = CLUSTER_DROP_FIRST,
    min_frequency: float = CLUSTER_MIN_FREQ,
    random_state: int = 42,
) -> Pipeline:
    """Unified clustering preprocessor (see src.features.preprocess.build_clustering_preprocessor).
    Always fit on TRAIN rows only."""
    return build_clustering_preprocessor(
        list(numeric), list(categorical), pca_var=pca_var, cat_weight=cat_weight,
        drop_first=drop_first, min_frequency=min_frequency, random_state=random_state,
    )


def space_kwargs(st: dict | None) -> dict:
    """Feature-space options from a settings() dict, ready for build_preprocessor.
    None keeps the module defaults, so older call sites keep working unchanged."""
    if st is None:
        return {}
    return {"pca_var": st["pca_var"], "cat_weight": st["categorical_weight"],
            "drop_first": st["onehot_drop_first"],
            "min_frequency": st["onehot_min_frequency"], "random_state": st["seed"]}


def space_record(pre, st: dict | None = None) -> dict:
    """The feature-space settings behind a result row, so every *_eval.csv records the
    preprocessing configuration it was produced with (spec section 12)."""
    w = pre.named_steps["weight"]
    n_out = len(pre.named_steps["ct"].get_feature_names_out())
    rec = {"space_dims": int(pre.named_steps["pca"].n_components_)
           if "pca" in pre.named_steps else n_out,
           "onehot_weight": round(float(w.weight_), 4)}
    if st is not None:
        rec.update({"onehot_drop_first": st["onehot_drop_first"],
                    "onehot_min_frequency": st["onehot_min_frequency"],
                    "pca_var": st["pca_var"]})
    return rec


def fit_preprocessor(train, val, numeric, categorical, st: dict | None = None):
    """Fit the preprocessor ONCE on train and transform train and val with it.
    Returns (fitted_preprocessor, Z_train, Z_val). Reuse the fitted object inside the
    saved model pipeline instead of fitting a second copy.
    Pass st=settings(cfg) to honour config.yaml; omit it for the module defaults."""
    cols = list(numeric) + list(categorical)
    pre = build_preprocessor(numeric, categorical, **space_kwargs(st)).fit(train[cols])
    w = pre.named_steps["weight"]
    sh = w.block_shares()
    print(f"  space: {len(cols)} raw cols -> {pre.transform(train.head(2)[cols]).shape[1]} dims"
          f" | one-hot weight x{sh['weight']:.3f}"
          f" | distance share numeric {sh['numeric_pct']:.1f}% / categorical"
          f" {sh['categorical_pct']:.1f}%")
    return pre, pre.transform(train[cols]), pre.transform(val[cols])


def eval_sample(train: pd.DataFrame, seed: int, size: int = EVAL_SAMPLE) -> pd.DataFrame:
    """The shared evaluation rows: a fixed-seed random sample of TRAIN rows.
    Chosen by row ID (sorted first), so the same IDs come back however the rows are
    ordered - every algorithm and every script gets exactly the same bookings."""
    ids = np.sort(train.index.to_numpy())
    pick = np.random.RandomState(seed).choice(len(ids), min(size, len(ids)), replace=False)
    return train.loc[np.sort(ids[pick])]


#  scoring
def silhouette_on_sample(Z, labels, seed: int, size: int = SIL_SAMPLE) -> float:
    """Silhouette on a fixed-seed random sample (the full score is O(n^2))."""
    idx = np.random.RandomState(seed).choice(len(Z), min(size, len(Z)), replace=False)
    return silhouette_score(Z[idx], labels[idx])


def cluster_sizes(labels) -> np.ndarray:
    """Rows per cluster, ignoring DBSCAN's noise label (-1).
    Only clusters that actually occur are counted: np.bincount would report a count of 0
    for a cluster id that is missing from this particular set of rows (which happens when
    a DBSCAN model with many clusters is scored on a sample), making the smallest cluster
    look like 0 % of the data."""
    labels = np.asarray(labels)
    real = labels[labels >= 0]
    return np.unique(real, return_counts=True)[1] if real.size else np.array([], dtype=int)


def smallest_cluster_pct(labels) -> float:
    sizes = cluster_sizes(labels)
    return float(sizes.min() / len(labels) * 100) if sizes.size else 0.0


def largest_cluster_pct(labels) -> float:
    """Size of the biggest cluster as a percentage of all rows. Catches the degenerate
    'one blob plus a few specks' solution that scores well on every geometry metric."""
    sizes = cluster_sizes(labels)
    return float(sizes.max() / len(labels) * 100) if sizes.size else 0.0


def score(Z, labels, seed: int, sil_size: int = SIL_SAMPLE) -> dict:
    """The unsupervised metrics every algorithm is judged on (no target involved):
      silhouette        (-1..1, higher better) - on a fixed-seed sample of sil_size rows
      davies_bouldin    (>= 0, lower better)   - all rows
      calinski_harabasz (>= 0, higher better)  - all rows
      smallest/largest_cluster_pct, n_clusters, noise_pct

    DBSCAN labels outliers -1. Those rows belong to no cluster, so the three geometry
    metrics are computed on the clustered rows only and the discarded share is reported
    separately as noise_pct. Algorithms that label every row (K-Means, GMM) are
    unaffected: they simply report noise_pct = 0.
    Fewer than two clusters leaves the geometry undefined, so those entries are NaN.

    silhouette_x_coverage = silhouette x share of rows that are clustered (not noise).
    Silhouette on clustered rows alone rewards throwing hard rows away as noise (measured:
    HDBSCAN, min_cluster_size=2000, min_samples 224 -> 448: silhouette 0.296 -> 0.332 while
    noise grew 15.8% -> 18.3%),
    so DBSCAN and HDBSCAN are ranked on this instead. For algorithms that label every row
    it equals the silhouette."""
    labels = np.asarray(labels)
    kept = labels >= 0
    k_labels, k_Z = labels[kept], Z[kept]
    n_clusters = int(len(np.unique(k_labels)))
    undefined = n_clusters < 2 or len(k_labels) <= n_clusters
    sil = float("nan") if undefined else silhouette_on_sample(k_Z, k_labels, seed, sil_size)
    return {
        "silhouette": sil,
        "silhouette_x_coverage": sil * float(kept.mean()),
        "davies_bouldin": float("nan") if undefined else davies_bouldin_score(k_Z, k_labels),
        "calinski_harabasz": float("nan") if undefined
        else calinski_harabasz_score(k_Z, k_labels),
        "smallest_cluster_pct": smallest_cluster_pct(labels),
        "largest_cluster_pct": largest_cluster_pct(labels),
        "n_clusters": n_clusters,
        "noise_pct": float((~kept).mean() * 100),
    }


def score_eval(Z_eval, labels_eval) -> dict:
    """Score labels of the shared evaluation sample. The sample is small (5,000 rows),
    so silhouette is EXACT here (no further sampling) - the number used to compare
    K-Means, GMM and Agglomerative on identical rows."""
    labels_eval = np.asarray(labels_eval)
    return score(Z_eval, labels_eval, seed=0, sil_size=len(labels_eval))


#  plots
def plot_pca(Z, labels, seed: int, path: Path,
             title: str = "K-Means clusters (train) in PCA 2-D space") -> None:
    """2-D PCA view of the clusters. Axis labels show how much variance each axis keeps,
    so readers know how much the flat picture hides."""
    pca = PCA(n_components=2, random_state=seed).fit(Z)
    P = pca.transform(Z)
    idx = np.random.RandomState(seed).choice(len(P), min(15_000, len(P)), replace=False)
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(P[idx, 0], P[idx, 1], c=labels[idx], cmap="tab10", s=4, alpha=0.6)
    ax.legend(*sc.legend_elements(), title="cluster", loc="best")
    ev = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC1 ({ev[0]:.1f}%)"); ax.set_ylabel(f"PC2 ({ev[1]:.1f}%)")
    ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


#  interpretation
def profile(df, labels, numeric, categorical) -> pd.DataFrame:
    """Describe each cluster: size, medians of the numeric inputs, most frequent category.
    IsCanceled is attached here only, AFTER clustering, to describe the groups - it never
    builds them. DepositType is NOT a clustering input (its 'Non Refund' level cancels
    99.8% of the time, so it would hand the clusters the cancellation answer); its
    non-refundable share is shown here, after clustering, for the same reason.

    IsReturning is reported the same way. It is no longer a clustering feature (see
    PROFILE_ONLY in src/features/feature_lists.py), but it is still worth reading per
    cluster, so it appears as a SHARE: what fraction of the group are returning guests,
    against a base rate of about 2.4%. A share is more informative than the old
    top_IsReturning, which could only ever print 0 or 1."""
    d = df.assign(cluster=labels)
    g = d.groupby("cluster")
    prof = g[numeric].median().add_prefix("median_")
    prof.insert(0, "size", g.size())
    prof.insert(1, "size_pct", (prof["size"] / len(d) * 100).round(1))
    for c in categorical:
        prof[f"top_{c}"] = g[c].agg(lambda s: s.value_counts().index[0])
    prof["non_refund_share_profile_only"] = g["DepositType"].agg(
        lambda s: (s == "Non Refund").mean()).round(3)
    prof["returning_share_profile_only"] = g["IsReturning"].mean().round(3)
    prof["cancel_rate_profile_only"] = g["IsCanceled"].mean().round(3)
    return prof


def flag_overlap(labels, flag) -> dict:
    """How closely does any single cluster coincide with a 0/1 column?

    Returns the best Jaccard overlap between one cluster and the rows where
    flag == 1, with that cluster's precision and recall against the flag.
    Jaccard is "rows in both, divided by rows in either": 1.0 means the cluster
    and the flag are the same set of bookings.

    Why it matters: a rare 0/1 flag is a direction in which a small group sits
    far from everything else, so a distance-based algorithm separates it first
    and the silhouette rises. A Jaccard near 1.0 means a cluster IS that column.
    The model has rediscovered something a one-line filter already finds, so the
    score it earns is not evidence that it found new structure.

    Measured on this branch with IsReturning still a feature: GMM 0.44, DBSCAN
    0.41, K-Means 0.27, Agglomerative 0.17, HDBSCAN 0.00 - no model was
    reproducing the flag, which is why dropping it cost nothing.
    """
    labels = np.asarray(labels)
    flag = np.asarray(flag).astype(bool)
    if len(labels) != len(flag):
        raise ValueError(f"labels ({len(labels)}) and flag ({len(flag)}) differ in length")
    best = {"flag_best_jaccard": 0.0, "flag_best_cluster": -1,
            "flag_best_precision": 0.0, "flag_best_recall": 0.0,
            "flag_rate_pct": float(flag.mean() * 100)}
    if not flag.any():
        return best
    for c in np.unique(labels[labels >= 0]):     # -1 is noise, not a cluster
        in_c = labels == c
        hit = int((in_c & flag).sum())
        if not hit:
            continue
        jac = hit / int((in_c | flag).sum())
        if jac > best["flag_best_jaccard"]:
            best.update(flag_best_jaccard=float(jac), flag_best_cluster=int(c),
                        flag_best_precision=float(hit / in_c.sum()),
                        flag_best_recall=float(hit / flag.sum()))
    return best
