"""The IsReturning ablation and the flag-overlap diagnostic.

The partitions here are built so the right answer is known before the test runs:
a cluster planted to coincide with a flag must score 1.0, a flag sprinkled evenly
across clusters must score low.
"""
import numpy as np
import pytest

from src.clustering.ablation import FLAG, SPACES, categorical_for, whole_to_int
from src.clustering.common import flag_overlap
from src.features.feature_lists import PROFILE_ONLY, get_feature_lists

CATS = ["MarketSegment", "CustomerType"]


# ------------------------------------------------- the decision this records
def test_is_returning_is_not_a_clustering_feature():
    """Dropped after the ablation: it took 2 of 12 categorical dimensions (a 0/1 flag
    becomes two redundant one-hot columns under onehot_drop_first=false) and left every
    model the same or better once removed."""
    fl = get_feature_lists("clustering")
    assert FLAG not in fl["numeric"] + fl["categorical"]


def test_the_raw_repeat_guest_columns_did_not_come_back_instead():
    fl = get_feature_lists("clustering")
    for col in ("IsRepeatedGuest", "PreviousBookingsNotCanceled"):
        assert col not in fl["numeric"] + fl["categorical"], f"{col} is a feature again"


def test_is_returning_stays_available_for_profiling():
    """Dropped as a feature, kept as a description."""
    assert FLAG in PROFILE_ONLY["clustering"]


# ---------------------------------------------------------- the two spaces
def test_comparison_space_adds_only_the_flag():
    assert categorical_for("current", CATS) == CATS
    assert categorical_for("with_IsReturning", CATS) == [*CATS, FLAG]
    assert set(SPACES) == {"current", "with_IsReturning"}


def test_fails_loudly_if_the_flag_becomes_a_feature_again():
    """Otherwise both spaces would be identical and the table would silently read
    'the flag changes nothing', the opposite of what it measured."""
    with pytest.raises(SystemExit, match="feature again"):
        categorical_for("current", [*CATS, FLAG])


def test_rejects_an_unknown_space():
    with pytest.raises(ValueError, match="unknown space"):
        categorical_for("sideways", CATS)


def test_csv_round_trip_restores_integer_parameters():
    """pandas reads min_samples=272 back as 272.0, which sklearn rejects."""
    out = whole_to_int({"min_samples": 272.0, "eps": 2.25, "init": "k-means++"})
    assert out == {"min_samples": 272, "eps": 2.25, "init": "k-means++"}
    assert isinstance(out["min_samples"], int) and isinstance(out["eps"], float)


# -------------------------------------------------------------- flag overlap
def test_a_cluster_that_is_the_flag_scores_one():
    labels = np.array([0] * 90 + [1] * 10)
    out = flag_overlap(labels, np.array([0] * 90 + [1] * 10))
    assert out["flag_best_jaccard"] == 1.0
    assert out["flag_best_cluster"] == 1
    assert out["flag_best_precision"] == 1.0 and out["flag_best_recall"] == 1.0
    assert out["flag_rate_pct"] == 10.0


def test_a_flag_spread_across_clusters_scores_low():
    labels = np.repeat([0, 1, 2, 3], 25)
    flag = np.tile([1] + [0] * 24, 4)        # one flagged row inside each cluster
    assert flag_overlap(labels, flag)["flag_best_jaccard"] < 0.3


def test_partial_overlap_reports_precision_and_recall():
    labels = np.array([0] * 90 + [1] * 10)
    flag = np.array([0] * 95 + [1] * 5)      # cluster 1 holds all 5, plus 5 others
    out = flag_overlap(labels, flag)
    assert out["flag_best_cluster"] == 1
    assert out["flag_best_recall"] == 1.0
    assert out["flag_best_precision"] == 0.5
    assert out["flag_best_jaccard"] == 0.5


def test_noise_is_not_a_cluster_and_an_empty_flag_is_safe():
    labels = np.array([-1] * 10 + [0] * 90)
    assert flag_overlap(labels, np.zeros(100))["flag_best_jaccard"] == 0.0
    # the only rows with the flag are noise, so no real cluster overlaps it
    assert flag_overlap(labels, np.array([1] * 10 + [0] * 90))["flag_best_cluster"] == -1


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError, match="differ in length"):
        flag_overlap(np.zeros(10), np.zeros(9))
