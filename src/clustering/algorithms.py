from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture

BASELINE_K = 5           
REG_COVAR = 1e-6         

BASELINE = {
    "kmeans": {"n_clusters": BASELINE_K, "n_init": 10},
    "gmm": {"n_components": BASELINE_K, "covariance_type": "full"},
    "agglomerative": {"n_clusters": BASELINE_K, "linkage": "ward"},
}

SUPPORTS_PREDICT = {"kmeans": True, "gmm": True, "agglomerative": False}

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
    return AgglomerativeClustering(**cfg)      # deterministic: takes no random_state


def describe(name: str, **params) -> str:
    """One-line description of a configuration, for the results tables."""
    cfg = {**BASELINE[name.lower()], **params}
    return ", ".join(f"{k}={v}" for k, v in sorted(cfg.items()))
