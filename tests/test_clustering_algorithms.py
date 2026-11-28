import numpy as np
import pytest
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from src.clustering.algorithms import (ALGORITHMS, BASELINE, BASELINE_K, SUPPORTS_PREDICT,
                                       describe, make_model)
from src.clustering.gmm_baseline import gmm_extras, plot_confidence


def blobs(n_per: int = 150, seed: int = 0):
    """Three well-separated groups in 2-D, with the labels that produced them."""
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0], [10, 0], [0, 10]])
    Z = np.vstack([c + rng.normal(0, 0.6, (n_per, 2)) for c in centres])
    return Z, np.repeat([0, 1, 2], n_per)


def test_every_algorithm_has_a_baseline_and_a_predict_flag():
    assert set(ALGORITHMS) == set(BASELINE) == set(SUPPORTS_PREDICT)
    assert ALGORITHMS == ("kmeans", "gmm", "agglomerative")


def test_baselines_all_start_from_the_same_cluster_count():
    """Comparable by construction: every algorithm begins with BASELINE_K groups."""
    assert BASELINE["kmeans"]["n_clusters"] == BASELINE_K
    assert BASELINE["gmm"]["n_components"] == BASELINE_K
    assert BASELINE["agglomerative"]["n_clusters"] == BASELINE_K


@pytest.mark.parametrize("name,cls", [("kmeans", KMeans), ("gmm", GaussianMixture),
                                      ("agglomerative", AgglomerativeClustering)])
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


def test_unknown_algorithm_fails_loudly():
    with pytest.raises(ValueError, match="Unknown algorithm"):
        make_model("dbscan", seed=42)


def test_supports_predict_matches_reality():
    Z, _ = blobs(30)
    for name, expected in SUPPORTS_PREDICT.items():
        model = make_model(name, seed=42, **({"n_components": 2} if name == "gmm"
                                             else {"n_clusters": 2}))
        model.fit(Z)
        assert hasattr(model, "predict") is expected, name


def test_describe_is_readable_and_sorted():
    assert describe("gmm") == "covariance_type=full, n_components=5"
    assert describe("gmm", n_components=3) == "covariance_type=full, n_components=3"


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
