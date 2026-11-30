import numpy as np
import pandas as pd

from src.clustering.tune import extender
from src.clustering.tune import eligible, pick_best

ST = {"min_cluster_pct": 2.0, "max_largest_pct": 80.0}


def results(**columns) -> pd.DataFrame:
    n = len(next(iter(columns.values())))
    base = {"failed": [""] * n, "smallest_cluster_pct": [10.0] * n,
            "largest_cluster_pct": [40.0] * n, "noise_pct": [0.0] * n}
    return pd.DataFrame({**base, **columns})


def test_pick_best_keeps_the_winning_n_clusters():
    # n_clusters is also a metric column; it must still come back as a parameter
    res = results(linkage=["ward", "ward"], n_clusters=[3, 5], silhouette=[0.4, 0.2])
    assert pick_best(res, "agglomerative", ST)[0] == {"linkage": "ward", "n_clusters": 3}


def test_eligible_rejects_one_giant_cluster():
    res = results(linkage=["ward", "ward"], n_clusters=[2, 3], silhouette=[0.66, 0.19],
                  largest_cluster_pct=[97.7, 57.0])
    assert list(eligible(res, "agglomerative", ST)) == [False, True]


def test_extender_labels_points_by_nearest_cluster_centre():
    Z = np.array([[0.0, 0.0], [0.2, 0.0], [10.0, 10.0], [10.2, 10.0]])
    nc = extender(Z, np.array([0, 0, 1, 1]))
    assert list(nc.predict(np.array([[1.0, 1.0], [9.0, 9.0]]))) == [0, 1]
