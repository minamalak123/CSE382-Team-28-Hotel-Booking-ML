from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture

BASELINE_K = 5
REG_COVAR = 1e-6

# DBSCAN rule of thumb: min_samples = 2 x the number of dimensions of the clustering
# space (Sander et al. 1998). The baselines DERIVE both DBSCAN numbers from the fitted
# space every run (min_samples_for(Z.shape[1]), then eps from the k-distance knee), so a
# change to the features can never leave a stale number behind. The two constants below
# are only fallbacks for make_model("dbscan") called without parameters.
MIN_SAMPLES_PER_DIM = 2
CLUSTER_SPACE_DIMS = 17      # 5 numeric + 12 one-hot (every level kept, 1 % pooling)


def min_samples_for(n_dims: int) -> int:
    """2 x dimensions, never below 4 (the usual floor for 2-D data)."""
    if n_dims < 1:
        raise ValueError(f"n_dims must be >= 1, got {n_dims}")
    return max(MIN_SAMPLES_PER_DIM * int(n_dims), 4)


DBSCAN_MIN_SAMPLES = min_samples_for(CLUSTER_SPACE_DIMS)   # = 34, fallback only
DBSCAN_KNEE_EPS = 1.21                                     # knee at 34-NN, fallback only

# HDBSCAN baseline: the smallest group it may call a cluster is ~2 % of the 46,867 train
# rows (the same min_cluster_pct rule the other algorithms are held to), and min_samples
# uses the same 2 x dimensions rule as DBSCAN.
HDBSCAN_MIN_CLUSTER_SIZE = 1000

BASELINE = {
    "kmeans": {"n_clusters": BASELINE_K, "n_init": 10},
    "gmm": {"n_components": BASELINE_K, "covariance_type": "full"},
    "agglomerative": {"n_clusters": BASELINE_K, "linkage": "ward"},
    "dbscan": {"eps": DBSCAN_KNEE_EPS, "min_samples": DBSCAN_MIN_SAMPLES},
    "hdbscan": {"min_cluster_size": HDBSCAN_MIN_CLUSTER_SIZE,
                "min_samples": DBSCAN_MIN_SAMPLES},
}

TAKES_CLUSTER_COUNT = ("kmeans", "gmm", "agglomerative")

SUPPORTS_N_INIT = ("kmeans", "gmm")

SUPPORTS_PREDICT = {"kmeans": True, "gmm": True, "agglomerative": False, "dbscan": False,
                    "hdbscan": False}

# Algorithms that choose the number of clusters themselves and label outliers -1 (noise).
DENSITY_BASED = ("dbscan", "hdbscan")

ALGORITHMS = tuple(BASELINE)


def make_model(name: str, seed: int, **params):
    """Build an unfitted model. `params` overrides the baseline values.
    The seed is applied wherever the algorithm has a random element."""
    name = name.lower()
    if name not in BASELINE:
        raise ValueError(f"Unknown algorithm '{name}', expected one of {ALGORITHMS}")
    cfg = {**BASELINE[name], **params}
    if name == "kmeans":
        return KMeans(random_state=seed, **cfg)
    if name == "gmm":
        return GaussianMixture(random_state=seed, reg_covar=REG_COVAR, **cfg)
    if name == "dbscan":
        return DBSCAN(n_jobs=-1, **cfg)
    if name == "hdbscan":
        # newer scikit-learn warns unless `copy` is set; older versions do not have it
        if "copy" in HDBSCAN().get_params():
            cfg.setdefault("copy", True)
        return HDBSCAN(n_jobs=-1, **cfg)
    return AgglomerativeClustering(**cfg)


def describe(name: str, **params) -> str:
    """One-line description of a configuration, for the results tables."""
    cfg = {**BASELINE[name.lower()], **params}
    return ", ".join(f"{k}={v}" for k, v in sorted(cfg.items()))
