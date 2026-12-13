from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture

BASELINE_K = 5
REG_COVAR = 1e-6

MIN_SAMPLES_PER_DIM = 2
CLUSTER_SPACE_DIMS = 14      # dimensions of the current clustering space


def min_samples_for(n_dims: int) -> int:
    if n_dims < 1:
        raise ValueError(f"n_dims must be >= 1, got {n_dims}")
    return max(MIN_SAMPLES_PER_DIM * int(n_dims), 4)


DBSCAN_MIN_SAMPLES = min_samples_for(CLUSTER_SPACE_DIMS)   # = 28, fallback only
DBSCAN_KNEE_EPS = 1.10                                     # fallback only, see above



BASELINE = {
    "kmeans": {"n_clusters": BASELINE_K, "n_init": 10},
    "gmm": {"n_components": BASELINE_K, "covariance_type": "full"},
    "agglomerative": {"n_clusters": BASELINE_K, "linkage": "ward"},
    "dbscan": {"eps": DBSCAN_KNEE_EPS, "min_samples": DBSCAN_MIN_SAMPLES},
}

TAKES_CLUSTER_COUNT = ("kmeans", "gmm", "agglomerative")

SUPPORTS_N_INIT = ("kmeans", "gmm")

SUPPORTS_PREDICT = {"kmeans": True, "gmm": True, "agglomerative": False, "dbscan": False}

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
    return AgglomerativeClustering(**cfg)     


def describe(name: str, **params) -> str:
    """One-line description of a configuration, for the results tables."""
    cfg = {**BASELINE[name.lower()], **params}
    return ", ".join(f"{k}={v}" for k, v in sorted(cfg.items()))
