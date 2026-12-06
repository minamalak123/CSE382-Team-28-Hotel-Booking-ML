from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from sklearn.metrics import silhouette_score

from src.clustering.common import (CLUSTER_BINARY, EVAL_SAMPLE, MIN_CLUSTER_PCT,
                                   build_preprocessor, clustering_filter, eval_sample,
                                   fit_preprocessor, profile, score, score_eval, settings,
                                   smallest_cluster_pct)
from src.clustering.kmeans_baseline import pick_k
from src.features.feature_lists import add_engineered_features, get_feature_lists
from tests.fakes import fake_raw_bookings

FL = get_feature_lists("clustering")
NUM, CAT = FL["numeric"], FL["categorical"]
RAW = Path("data/raw/H2.csv")
SPLIT = Path("artifacts/split_indices.csv")


def fake_train() -> pd.DataFrame:
    return add_engineered_features(fake_raw_bookings(n_unique=300, seed=1))


def three_blobs(n_per: int = 200, seed: int = 0):
    """Three well-separated groups in 2-D, with known labels."""
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0], [10, 0], [0, 10]])
    Z = np.vstack([c + rng.normal(0, 0.5, (n_per, 2)) for c in centres])
    labels = np.repeat([0, 1, 2], n_per)
    return Z, labels


# ----------------------------------------------------------- Part A: fake data
def test_features_exclude_target_and_leaks():
    for col in ("IsCanceled", "ReservationStatus", "ReservationStatusDate",
                "AssignedRoomType", "BookingChanges", "RequiredCarParkingSpaces"):
        assert col not in NUM + CAT


def test_filter_drops_zero_nights_and_free_stays_keeps_ids():
    df = fake_train()
    df.loc[df.index[0], "ADR"] = 0.0
    df.loc[df.index[1], ["StaysInWeekendNights", "StaysInWeekNights", "TotalNights"]] = 0
    out = clustering_filter(df, "test")
    assert df.index[0] not in out.index and df.index[1] not in out.index
    expected = df[(df["TotalNights"] > 0) & (df["ADR"] > 0)]
    assert out.index.equals(expected.index)                # exactly those rows, IDs kept


def test_preprocessor_shape_and_no_missing():
    df = fake_train()
    df.loc[df.index[0], "ADR"] = np.nan
    df.loc[df.index[1], "MarketSegment"] = None
    pre_no_pca = build_preprocessor(NUM, CAT, pca_var=None).fit(df[NUM + CAT])
    Z_raw = pre_no_pca.transform(df[NUM + CAT])
    assert Z_raw.shape[0] == len(df)
    assert not np.isnan(Z_raw).any()

    pre = build_preprocessor(NUM, CAT).fit(df[NUM + CAT])
    Z = pre.transform(df[NUM + CAT])
    assert Z.shape[0] == len(df)
    assert 2 <= Z.shape[1] <= Z_raw.shape[1]
    assert not np.isnan(Z).any()


def test_preprocessor_scales_continuous_and_preserves_binary():
    df = fake_train()
    pre = build_preprocessor(NUM, CAT, pca_var=None).fit(df[NUM + CAT])
    Z = pre.transform(df[NUM + CAT])
    cont = [c for c in NUM if c not in CLUSTER_BINARY]
    binary = [c for c in NUM if c in CLUSTER_BINARY]
    Z_cont = Z[:, :len(cont)]
    varying = df[cont].nunique().values > 1
    assert np.allclose(Z_cont[:, varying].mean(axis=0), 0, atol=1e-6)
    assert np.allclose(Z_cont[:, varying].std(axis=0), 1, atol=1e-6)
    # binary column is weighted (0.5) and NOT z-scored into huge values
    Z_bin = Z[:, len(cont):len(cont) + len(binary)]
    assert np.all((Z_bin >= 0.0) & (Z_bin <= 0.5))


def test_score_rewards_clear_clusters_and_penalises_random_ones():
    Z, labels = three_blobs()
    good = score(Z, labels, seed=42)
    bad = score(Z, np.random.default_rng(0).integers(0, 3, len(Z)), seed=42)
    assert good["silhouette"] > 0.8 and bad["silhouette"] < 0.1
    assert good["davies_bouldin"] < bad["davies_bouldin"]
    assert good["calinski_harabasz"] > bad["calinski_harabasz"]
    assert good["smallest_cluster_pct"] == pytest.approx(100 / 3)
    assert good["n_clusters"] == 3


def test_smallest_cluster_pct():
    assert smallest_cluster_pct(np.array([0] * 98 + [1] * 2)) == pytest.approx(2.0)


def test_profile_one_row_per_cluster_and_sizes_add_up():
    df = fake_train()
    labels = np.arange(len(df)) % 3
    prof = profile(df, labels, NUM, CAT)
    assert list(prof.index) == [0, 1, 2]
    assert prof["size"].sum() == len(df)
    assert prof["size_pct"].sum() == pytest.approx(100, abs=0.2)
    assert "cancel_rate_profile_only" in prof.columns       # described AFTER clustering


def test_pick_k_skips_k2_and_tiny_clusters():
    res = pd.DataFrame({
        "k": [2, 3, 4, 5, 6],
        "silhouette_train": [0.90, 0.20, 0.21, 0.25, 0.30],  # k=2 and k=6 look best...
        "smallest_cluster_pct": [2.5, 5.0, 4.0, 3.0, 0.9],   # ...but k=6 has a 0.9 % niche
    })
    assert pick_k(res) == 5


def test_settings_defaults_and_config_override():
    base = {"project": {"random_seed": 7}}
    d = settings(base)
    assert d == {"seed": 7, "min_cluster_pct": MIN_CLUSTER_PCT,
                 "silhouette_sample_size": 10_000, "eval_sample_size": EVAL_SAMPLE,
                 "dbscan_max_noise_pct": 30.0, "dbscan_max_clusters": 20,
                 "dbscan_max_largest_pct": 80.0, "max_largest_pct": 80.0}
    o = settings({**base, "clustering": {"eval_sample_size": 123, "min_cluster_pct": 5}})
    assert o["eval_sample_size"] == 123 and o["min_cluster_pct"] == 5.0


def test_eval_sample_is_fixed_and_independent_of_row_order():
    df = fake_train()
    a = eval_sample(df, seed=42, size=100)
    b = eval_sample(df.sample(frac=1, random_state=3), seed=42, size=100)  # shuffled
    assert len(a) == 100 and a.index.is_unique
    assert set(a.index) <= set(df.index)                    # only training rows
    assert a.index.equals(b.index)                          # same bookings either way
    assert not a.index.equals(eval_sample(df, seed=1, size=100).index)   # seed matters
    assert len(eval_sample(df, seed=42, size=10**6)) == len(df)          # capped at n


def test_score_eval_silhouette_is_exact():
    Z, labels = three_blobs(n_per=100)
    assert score_eval(Z, labels)["silhouette"] == pytest.approx(silhouette_score(Z, labels))


def test_fit_preprocessor_fits_once_on_train_only():
    df = fake_train()
    train, val = df.iloc[:400], df.iloc[400:].copy()
    val["ADR"] = val["ADR"] + 1_000                          # extreme val must not move stats
    pre, Z_tr, Z_va = fit_preprocessor(train, val, NUM, CAT)
    ref = build_preprocessor(NUM, CAT).fit(train[NUM + CAT])
    assert np.allclose(Z_tr, ref.transform(train[NUM + CAT]))
    assert np.allclose(Z_va, ref.transform(val[NUM + CAT]))
    assert Z_va.shape[0] == len(val)


# ----------------------------------------------------------- Part B: real data
@pytest.mark.skipif(not (RAW.exists() and SPLIT.exists()),
                    reason="needs data/raw/H2.csv and artifacts/split_indices.csv")
def test_real_data_rows_and_dimensions():
    from src.clustering.common import load_cluster_data
    _, train, val, numeric, categorical = load_cluster_data()
    assert len(train) == 46_867 and len(val) == 15_601     # after the 0-night / ADR<=0 filter
    pre = build_preprocessor(numeric, categorical).fit(train[numeric + categorical])
    Z_val = pre.transform(val[numeric + categorical])
    assert 4 <= Z_val.shape[1] <= 12
    assert not np.isnan(Z_val).any()


@pytest.mark.skipif(not (RAW.exists() and SPLIT.exists()),
                    reason="needs data/raw/H2.csv and artifacts/split_indices.csv")
def test_real_eval_sample_is_5000_training_rows():
    from src.clustering.common import load_cluster_data
    cfg, train, val, *_ = load_cluster_data()
    st = settings(cfg)
    ev = eval_sample(train, st["seed"], st["eval_sample_size"])
    assert len(ev) == 5_000
    assert set(ev.index) <= set(train.index) and not set(ev.index) & set(val.index)