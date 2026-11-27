import numpy as np
import pandas as pd
import pytest

from src.clustering.algorithms import ALGORITHMS
from src.clustering.tune import (CRITERION, TUNING_N_INIT, eligible, evaluate_config,
                                 param_grid, pick_best)


def blobs(n_per: int = 120, seed: int = 0):
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0], [10, 0], [0, 10]])
    return np.vstack([c + rng.normal(0, 0.6, (n_per, 2)) for c in centres])


def results(**columns) -> pd.DataFrame:
    """A small results table with the columns pick_best needs."""
    n = len(next(iter(columns.values())))
    base = {"failed": [""] * n, "smallest_cluster_pct": [10.0] * n, "n_init": [3] * n}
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


# ----------------------------------------------------------- eligibility and choice
def test_eligible_rejects_failures_and_tiny_clusters():
    res = results(silhouette=[0.5, 0.9, 0.9],
                  failed=["", "ValueError: boom", ""],
                  smallest_cluster_pct=[5.0, 5.0, 0.4])
    assert list(eligible(res, 2.0)) == [True, False, False]


def test_pick_best_takes_the_lowest_bic_for_gmm():
    res = results(n_components=[2, 3, 4], bic_train=[-100.0, -500.0, -300.0])
    params, why = pick_best(res, "gmm", 2.0)
    assert params == {"n_components": 3}
    assert "bic_train" in why and "3 of 3" in why


def test_pick_best_takes_the_highest_silhouette_for_kmeans():
    res = results(n_clusters_param=[2, 3], silhouette=[0.2, 0.6])
    assert pick_best(res, "kmeans", 2.0)[0] == {"n_clusters_param": 3}


def test_pick_best_skips_a_better_score_with_a_tiny_cluster():
    """The 0.4 % configuration scores best but is not a usable segmentation."""
    res = results(n_components=[4, 9], bic_train=[-100.0, -900.0],
                  smallest_cluster_pct=[6.0, 0.4])
    params, why = pick_best(res, "gmm", 2.0)
    assert params == {"n_components": 4} and "1 of 2" in why


def test_pick_best_fails_clearly_when_nothing_is_eligible():
    res = results(n_components=[2], bic_train=[-1.0], smallest_cluster_pct=[0.1])
    with pytest.raises(RuntimeError, match="No configuration"):
        pick_best(res, "gmm", 2.0)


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
    assert not eligible(pd.DataFrame([{**row, "smallest_cluster_pct": 50.0}]), 2.0).iloc[0]


def test_evaluate_config_works_for_kmeans_too():
    Z = blobs()
    row = evaluate_config("kmeans", {"n_clusters": 3}, Z, Z, seed=42)
    assert row["failed"] == "" and row["n_clusters"] == 3 and row["silhouette"] > 0.8
    assert "bic_train" not in row                           # BIC is a GMM-only number
