import numpy as np
import pytest
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from src.clustering.algorithms import (ALGORITHMS, BASELINE, BASELINE_K, DBSCAN_KNEE_EPS,
                                       DBSCAN_MIN_SAMPLES, DENSITY_BASED,
                                       HDBSCAN_MIN_CLUSTER_SIZE, SUPPORTS_PREDICT,
                                       TAKES_CLUSTER_COUNT, describe, make_model)
from src.clustering.gmm_baseline import gmm_extras, plot_confidence
from src.clustering.hdbscan_baseline import hdbscan_extras, plot_membership


def blobs(n_per: int = 150, seed: int = 0):
    """Three well-separated groups in 2-D, with the labels that produced them."""
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0], [10, 0], [0, 10]])
    Z = np.vstack([c + rng.normal(0, 0.6, (n_per, 2)) for c in centres])
    return Z, np.repeat([0, 1, 2], n_per)


# ----------------------------------------------------------- the registry
def test_every_algorithm_has_a_baseline_and_a_predict_flag():
    assert set(ALGORITHMS) == set(BASELINE) == set(SUPPORTS_PREDICT)
    assert set(ALGORITHMS) == {"kmeans", "gmm", "agglomerative", "dbscan", "hdbscan"}


def test_baselines_all_start_from_the_same_cluster_count():
    """Comparable by construction: every algorithm that is TOLD how many groups to make
    begins with BASELINE_K. DBSCAN decides the count itself, so it is not in that list."""
    assert set(TAKES_CLUSTER_COUNT) == {"kmeans", "gmm", "agglomerative"}
    assert BASELINE["kmeans"]["n_clusters"] == BASELINE_K
    assert BASELINE["gmm"]["n_components"] == BASELINE_K
    assert BASELINE["agglomerative"]["n_clusters"] == BASELINE_K
    assert "dbscan" not in TAKES_CLUSTER_COUNT
    assert BASELINE["dbscan"] == {"eps": DBSCAN_KNEE_EPS, "min_samples": DBSCAN_MIN_SAMPLES}
    assert "hdbscan" not in TAKES_CLUSTER_COUNT
    assert BASELINE["hdbscan"] == {"min_cluster_size": HDBSCAN_MIN_CLUSTER_SIZE,
                                   "min_samples": DBSCAN_MIN_SAMPLES}
    assert set(DENSITY_BASED) == {"dbscan", "hdbscan"}


@pytest.mark.parametrize("name,cls", [("kmeans", KMeans), ("gmm", GaussianMixture),
                                      ("agglomerative", AgglomerativeClustering),
                                      ("dbscan", DBSCAN), ("hdbscan", HDBSCAN)])
def test_make_model_builds_the_right_class_with_baseline_settings(name, cls):
    m = make_model(name, seed=42)
    assert isinstance(m, cls)
    for key, value in BASELINE[name].items():
        assert getattr(m, key) == value


def test_params_override_the_baseline_without_changing_it():
    m = make_model("gmm", seed=42, n_components=3, covariance_type="diag")
    assert m.n_components == 3 and m.covariance_type == "diag"
    assert BASELINE["gmm"]["n_components"] == BASELINE_K      # registry untouched


def test_seed_is_applied_where_the_algorithm_is_random():
    assert make_model("kmeans", seed=7).random_state == 7
    assert make_model("gmm", seed=7).random_state == 7
    assert not hasattr(make_model("agglomerative", seed=7), "random_state")
    assert not hasattr(make_model("dbscan", seed=7), "random_state")
    assert not hasattr(make_model("hdbscan", seed=7), "random_state")


def test_unknown_algorithm_fails_loudly():
    with pytest.raises(ValueError, match="Unknown algorithm"):
        make_model("spectral", seed=42)


PARAMS_FOR_TWO_GROUPS = {"kmeans": {"n_clusters": 2}, "gmm": {"n_components": 2},
                         "agglomerative": {"n_clusters": 2},
                         "dbscan": {"eps": 1.5, "min_samples": 5},
                         "hdbscan": {"min_cluster_size": 10, "min_samples": 5}}


def test_supports_predict_matches_reality():
    """DBSCAN and Ward linkage only label the rows they were fitted on, which is why
    they cannot serve live predictions in the application."""
    Z, _ = blobs(30)
    for name, expected in SUPPORTS_PREDICT.items():
        make_model(name, seed=42, **PARAMS_FOR_TWO_GROUPS[name]).fit(Z)
        assert hasattr(make_model(name, 42, **PARAMS_FOR_TWO_GROUPS[name]),
                       "predict") is expected, name


def test_describe_is_readable_and_sorted():
    assert describe("gmm") == "covariance_type=full, n_components=5"
    assert describe("gmm", n_components=3) == "covariance_type=full, n_components=3"


# ----------------------------------------------------------- GMM behaviour
def test_gmm_recovers_planted_groups():
    Z, truth = blobs()
    labels = make_model("gmm", seed=42, n_components=3).fit(Z).predict(Z)
    assert adjusted_rand_score(truth, labels) > 0.99


def test_gmm_is_deterministic_for_a_fixed_seed():
    Z, _ = blobs()
    a = make_model("gmm", seed=42, n_components=3).fit(Z).predict(Z)
    b = make_model("gmm", seed=42, n_components=3).fit(Z).predict(Z)
    assert np.array_equal(a, b)


def test_gmm_extras_reports_fit_quality_and_confidence():
    Z, _ = blobs()
    model = make_model("gmm", seed=42, n_components=3).fit(Z)
    e = gmm_extras(model, Z)
    assert set(e) == {"bic", "aic", "mean_max_proba", "ambiguous_pct",
                      "converged", "n_iter"}
    assert np.isfinite(e["bic"]) and np.isfinite(e["aic"])
    assert e["converged"] is True and e["n_iter"] >= 1
    assert 0.95 < e["mean_max_proba"] <= 1.0      # separated blobs: near-certain labels
    assert e["ambiguous_pct"] < 1.0


def test_bic_prefers_the_true_number_of_components():
    """Three planted groups: BIC should be lowest (best) at 3, not at 1 or 6."""
    Z, _ = blobs()
    bic = {k: make_model("gmm", seed=42, n_components=k).fit(Z).bic(Z) for k in (1, 3, 6)}
    assert bic[3] < bic[1] and bic[3] < bic[6]


def test_gmm_confidence_is_low_when_groups_overlap():
    """Two heavily overlapping groups: the model should be visibly unsure."""
    rng = np.random.default_rng(0)
    Z = np.vstack([rng.normal(0, 1, (300, 2)), rng.normal(0.3, 1, (300, 2))])
    e = gmm_extras(make_model("gmm", seed=42, n_components=2).fit(Z), Z)
    assert e["mean_max_proba"] < 0.90 and e["ambiguous_pct"] > 10


def test_plot_confidence_writes_a_file(tmp_path):
    path = tmp_path / "conf.png"
    plot_confidence(np.random.default_rng(0).uniform(0.5, 1.0, 500), path)
    assert path.exists() and path.stat().st_size > 1000


# ----------------------------------------------------------- HDBSCAN behaviour
def test_hdbscan_recovers_planted_groups_without_being_told_how_many():
    Z, truth = blobs()
    labels = make_model("hdbscan", seed=42, min_cluster_size=20, min_samples=5).fit(Z).labels_
    kept = labels >= 0
    assert len(np.unique(labels[kept])) == 3 and kept.mean() > 0.9
    assert adjusted_rand_score(truth[kept], labels[kept]) > 0.99


def test_hdbscan_leaves_a_far_outlier_as_noise():
    Z, _ = blobs()
    Z = np.vstack([Z, [[50.0, 50.0]]])
    labels = make_model("hdbscan", seed=42, min_cluster_size=20, min_samples=5).fit(Z).labels_
    assert labels[-1] == -1


def test_hdbscan_extras_and_membership_plot(tmp_path):
    Z, _ = blobs()
    model = make_model("hdbscan", seed=42, min_cluster_size=20, min_samples=5).fit(Z)
    e = hdbscan_extras(model)
    assert set(e) == {"mean_membership", "weak_member_pct"}
    assert 0.0 < e["mean_membership"] <= 1.0 and 0.0 <= e["weak_member_pct"] <= 100.0
    path = tmp_path / "membership.png"
    plot_membership(model, path)
    assert path.exists() and path.stat().st_size > 1000


# ----------------------------------------------------------- DBSCAN rule of thumb
def test_min_samples_is_twice_the_dimensions_with_a_floor():
    from src.clustering.algorithms import CLUSTER_SPACE_DIMS, min_samples_for
    assert min_samples_for(17) == 34
    assert min_samples_for(1) == 4                       # floor for tiny spaces
    assert DBSCAN_MIN_SAMPLES == min_samples_for(CLUSTER_SPACE_DIMS)
    with pytest.raises(ValueError):
        min_samples_for(0)
