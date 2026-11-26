from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: save files, never open windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.data.eda import CONFIG_PATH, load_config, load_h2
from src.data.split import clean_rows, load_split
from src.features.feature_lists import add_engineered_features, get_feature_lists

OUT_DIR = Path("outputs/clustering")
ART_DIR = Path("artifacts")
SKEWED = ["LeadTime", "TotalNights", "PreviousBookingsNotCanceled", "TotalOfSpecialRequests"]
SIL_SAMPLE = 10_000      # silhouette costs O(n^2); a fixed-seed sample keeps it fast
MIN_CLUSTER_PCT = 2.0    # a "segment" smaller than this is a niche, not a customer group
EVAL_SAMPLE = 5_000      # shared rows on which every algorithm is compared


def settings(cfg: dict) -> dict:
    """Clustering settings from config.yaml, falling back to the defaults above."""
    c = cfg.get("clustering", {}) or {}
    return {
        "seed": cfg["project"]["random_seed"],
        "min_cluster_pct": float(c.get("min_cluster_pct", MIN_CLUSTER_PCT)),
        "silhouette_sample_size": int(c.get("silhouette_sample_size", SIL_SAMPLE)),
        "eval_sample_size": int(c.get("eval_sample_size", EVAL_SAMPLE)),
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
def build_preprocessor(numeric, categorical) -> ColumnTransformer:
    """log1p + scale for skewed numbers, scale for the rest, one-hot for categories.
    Always fit on TRAIN rows only."""
    skewed = [c for c in numeric if c in SKEWED]
    plain = [c for c in numeric if c not in SKEWED]
    return ColumnTransformer([
        ("log_scale", Pipeline([("log", FunctionTransformer(np.log1p)),
                                ("scale", StandardScaler())]), skewed),
        ("scale", StandardScaler(), plain),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])


def fit_preprocessor(train, val, numeric, categorical):
    """Fit the preprocessor ONCE on train and transform train and val with it.
    Returns (fitted_preprocessor, Z_train, Z_val). Reuse the fitted object inside the
    saved model pipeline instead of fitting a second copy."""
    cols = numeric + categorical
    pre = build_preprocessor(numeric, categorical).fit(train[cols])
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


def smallest_cluster_pct(labels) -> float:
    """Size of the smallest cluster as a percentage of all rows."""
    return np.bincount(labels).min() / len(labels) * 100


def score(Z, labels, seed: int, sil_size: int = SIL_SAMPLE) -> dict:
    """The unsupervised metrics every algorithm is judged on (no target involved):
      silhouette        (-1..1, higher better) - on a fixed-seed sample of sil_size rows
      davies_bouldin    (>= 0, lower better)   - all rows
      calinski_harabasz (>= 0, higher better)  - all rows
      smallest_cluster_pct, n_clusters"""
    labels = np.asarray(labels)
    return {
        "silhouette": silhouette_on_sample(Z, labels, seed, sil_size),
        "davies_bouldin": davies_bouldin_score(Z, labels),
        "calinski_harabasz": calinski_harabasz_score(Z, labels),
        "smallest_cluster_pct": smallest_cluster_pct(labels),
        "n_clusters": int(len(np.unique(labels))),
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
    builds them. DepositType IS one of the clustering inputs; its non-refundable share is
    shown because it is strongly linked to cancellation."""
    d = df.assign(cluster=labels)
    g = d.groupby("cluster")
    prof = g[numeric].median().add_prefix("median_")
    prof.insert(0, "size", g.size())
    prof.insert(1, "size_pct", (prof["size"] / len(d) * 100).round(1))
    for c in categorical:
        prof[f"top_{c}"] = g[c].agg(lambda s: s.value_counts().index[0])
    prof["non_refund_share_profile_only"] = g["DepositType"].agg(
        lambda s: (s == "Non Refund").mean()).round(3)
    prof["cancel_rate_profile_only"] = g["IsCanceled"].mean().round(3)
    return prof
