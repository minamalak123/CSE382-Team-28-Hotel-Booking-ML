from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture

BASELINE_K = 5
REG_COVAR = 1e-6

DBSCAN_MIN_SAMPLES = 34

DBSCAN_KNEE_EPS = 1.21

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
