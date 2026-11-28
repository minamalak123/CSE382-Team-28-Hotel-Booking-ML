import numpy as np
import pandas as pd
import pytest

from src.clustering.algorithms import ALGORITHMS, SUPPORTS_N_INIT
from src.clustering.tune import (CRITERION, TUNING_N_INIT, eligible, evaluate_config,
                                 param_grid, pick_best)


def blobs(n_per: int = 120, seed: int = 0):
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0], [10, 0], [0, 10]])
    return np.vstack([c + rng.normal(0, 0.6, (n_per, 2)) for c in centres])


ST = {"min_cluster_pct": 2.0, "dbscan_max_noise_pct": 30.0,
      "dbscan_max_clusters": 20, "dbscan_max_largest_pct": 80.0}


def results(**columns) -> pd.DataFrame:
    """A small results table with the columns eligible()/pick_best() need."""
    n = len(next(iter(columns.values())))
    base = {"failed": [""] * n, "smallest_cluster_pct": [10.0] * n, "n_init": [3] * n,
            "n_clusters": [5] * n, "largest_cluster_pct": [40.0] * n, "noise_pct": [0.0] * n}
    return pd.DataFrame({**base, **columns})


# ----------------------------------------------------------- the grid
def test_param_grid_is_the_full_product_in_a_fixed_order():
    grid = param_grid({"b": [1, 2], "a": ["x", "y", "z"]})
    assert len(grid) == 6
    assert list(grid[0]) == ["a", "b"]                      # keys sorted, so runs repeat
    assert grid[:3] == [{"a": "x", "b": 1}, {"a": "x", "b": 2}, {"a": "y", "b": 1}]
    assert param_grid({"b": [1, 2], "a": ["x", "y", "z"]}) == grid     # deterministic


def test_param_grid_handles_a_single_value():
    assert param_grid({"k": [4]}) == [{"k": 4}]


def test_every_algorithm_has_a_tuning_criterion():
    assert set(CRITERION) == set(ALGORITHMS)
    for metric, direction in CRITERION.values():
        assert direction in ("min", "max")


def test_gmm_is_ranked_by_bic_not_silhouette():
    """A GMM maximises likelihood, so silhouette would judge it by another
    algorithm's objective (see the Milestone 2 report)."""
    assert CRITERION["gmm"] == ("bic_train", "min")
    assert CRITERION["kmeans"] == ("silhouette", "max")
    assert CRITERION["dbscan"] == ("silhouette", "max")


def test_only_restartable_algorithms_get_n_init():
    assert set(SUPPORTS_N_INIT) == {"kmeans", "gmm"}


# ----------------------------------------------------------- eligibility and choice
def test_eligible_rejects_failures_and_tiny_clusters():
    res = results(silhouette=[0.5, 0.9, 0.9, 0.9],
                  failed=["", "ValueError: boom", "", ""],
                  smallest_cluster_pct=[5.0, 5.0, 0.4, 5.0],
                  n_clusters=[5, 5, 5, 1])          # last one found a single cluster
    assert list(eligible(res, "kmeans", ST)) == [True, False, False, False]


def test_dbscan_eligibility_uses_its_own_three_limits():
    """min_cluster_pct is not applied to DBSCAN: it always leaves tiny dense pockets.
    Noise, cluster count and the size of the biggest cluster are what matter."""
    res = results(silhouette=[0.6, 0.6, 0.6, 0.6, 0.6],
                  smallest_cluster_pct=[0.01, 0.01, 0.01, 0.01, 0.01],   # would fail K-Means rule
                  noise_pct=[1.0, 45.0, 1.0, 1.0, 1.0],
                  n_clusters=[15, 15, 300, 15, 15],
                  largest_cluster_pct=[40.0, 40.0, 40.0, 97.0, 40.0])
    assert list(eligible(res, "dbscan", ST)) == [True, False, False, False, True]


def test_pick_best_takes_the_lowest_bic_for_gmm():
    res = results(n_components=[2, 3, 4], bic_train=[-100.0, -500.0, -300.0])
    params, why = pick_best(res, "gmm", ST)
    assert params == {"n_components": 3}
    assert "bic_train" in why and "3 of 3" in why


def test_pick_best_takes_the_highest_silhouette_for_kmeans():
    res = results(n_clusters_param=[2, 3], silhouette=[0.2, 0.6])
    assert pick_best(res, "kmeans", ST)[0] == {"n_clusters_param": 3}


def test_pick_best_skips_a_better_score_with_a_tiny_cluster():
    """The 0.4 % configuration scores best but is not a usable segmentation."""
    res = results(n_components=[4, 9], bic_train=[-100.0, -900.0],
                  smallest_cluster_pct=[6.0, 0.4])
    params, why = pick_best(res, "gmm", ST)
    assert params == {"n_components": 4} and "1 of 2" in why


def test_pick_best_fails_clearly_when_nothing_is_eligible():
    res = results(n_components=[2], bic_train=[-1.0], smallest_cluster_pct=[0.1])
    with pytest.raises(RuntimeError, match="No configuration"):
        pick_best(res, "gmm", ST)


# ----------------------------------------------------------- running one configuration
def test_evaluate_config_scores_a_working_gmm():
    Z = blobs()
    row = evaluate_config("gmm", {"n_components": 3, "covariance_type": "full"}, Z, Z, seed=42)
    assert row["failed"] == ""
    assert row["n_clusters"] == 3 and row["n_init"] == TUNING_N_INIT
    assert row["silhouette"] > 0.8
    assert np.isfinite(row["bic_train"]) and np.isfinite(row["aic_train"])
    assert row["converged"] is True
    assert 0.95 < row["mean_max_proba_train"] <= 1.0
    assert row["fit_seconds"] >= 0


def test_evaluate_config_records_a_failure_instead_of_crashing():
    """More components than rows cannot be fitted: the search must carry on."""
    Z = blobs(n_per=2)                                      # only 6 rows
    row = evaluate_config("gmm", {"n_components": 20, "covariance_type": "full"}, Z, Z, 42)
    assert row["failed"] and "n_clusters" not in row
    bad = pd.DataFrame([{**row, "smallest_cluster_pct": 50.0, "n_clusters": 5}])
    assert not eligible(bad, "gmm", ST).iloc[0]


def test_evaluate_config_works_for_kmeans_too():
    Z = blobs()
    row = evaluate_config("kmeans", {"n_clusters": 3}, Z, Z, seed=42)
    assert row["failed"] == "" and row["n_clusters"] == 3 and row["silhouette"] > 0.8
    assert "bic_train" not in row                           # BIC is a GMM-only number


# ----------------------------------------------------------- DBSCAN specifics
def test_evaluate_config_reads_labels_back_for_dbscan():
    """DBSCAN has no predict(): it is fitted on the full set and the evaluation rows,
    a subset of it, read their labels out by position."""
    Z = blobs()
    pos = np.arange(0, len(Z), 3)                  # a third of the rows
    row = evaluate_config("dbscan", {"eps": 1.5, "min_samples": 5}, Z, Z[pos], 42, pos)
    assert row["failed"] == "" and row["n_clusters"] == 3
    assert "n_init" not in row                     # DBSCAN has no restarts
    assert row["noise_pct"] < 5


def test_dbscan_labels_outliers_as_noise():
    """A point far from everything must be left out, not forced into a cluster."""
    Z = np.vstack([blobs(), [[50.0, 50.0]] * 3])
    row = evaluate_config("dbscan", {"eps": 1.5, "min_samples": 10}, Z, Z, 42,
                          np.arange(len(Z)))
    assert row["noise_pct"] > 0 and row["n_clusters"] == 3
