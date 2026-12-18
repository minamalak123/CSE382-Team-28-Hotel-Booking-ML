from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from sklearn.metrics import silhouette_score

from src.clustering.common import (EVAL_SAMPLE, MIN_CLUSTER_PCT, build_preprocessor,
                                   clustering_filter, eval_sample, fit_preprocessor, profile,
                                   score, score_eval, settings, smallest_cluster_pct,
                                   space_kwargs)
from src.features.preprocess import (CLUSTER_CAT_WEIGHT, CLUSTER_DROP_FIRST, CLUSTER_MIN_FREQ,
                                     CLUSTER_PCA_VAR, CategoricalBlockWeight)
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


def test_repeat_guest_columns_are_not_clustering_features():
    """IsReturning was dropped entirely after the ablation (src/clustering/ablation.py):
    under onehot_drop_first=false a 0/1 flag becomes two redundant one-hot columns, and
    removing it left every model the same or better. The two raw columns it once
    replaced must not reappear in its place."""
    for col in ("IsReturning", "IsRepeatedGuest", "PreviousBookingsNotCanceled"):
        assert col not in NUM + CAT, f"{col} is a clustering feature again"


def test_no_rare_binary_flag_sits_in_the_numeric_block():
    """The hazard that moved IsReturning out of the numeric block in the first place,
    kept as a general rule so the next rare flag does not repeat it.

    A near-constant 0/1 column through PowerTransformer(standardize=True) collapses to
    a two-valued step and the rare level lands several standard deviations out - far
    enough for K-Means to spend a whole cluster on it. Any such flag belongs in the
    categorical block, or nowhere."""
    df = fake_train()
    for col in NUM:
        values = set(df[col].dropna().unique())
        assert not values <= {0, 1}, (
            f"{col} is a 0/1 flag in the numeric block; the power transform will "
            f"blow its rare level out to several SD. Move it to the categorical "
            f"block or drop it.")


def test_is_returning_is_the_union_of_the_two_raw_flags():
    df = fake_raw_bookings(n_unique=50, seed=5)
    df.loc[df.index[0], ["IsRepeatedGuest", "PreviousBookingsNotCanceled"]] = [0, 0]
    df.loc[df.index[1], ["IsRepeatedGuest", "PreviousBookingsNotCanceled"]] = [1, 0]
    df.loc[df.index[2], ["IsRepeatedGuest", "PreviousBookingsNotCanceled"]] = [0, 3]
    df.loc[df.index[3], ["IsRepeatedGuest", "PreviousBookingsNotCanceled"]] = [1, 2]
    out = add_engineered_features(df)
    assert list(out["IsReturning"].iloc[:4]) == [0, 1, 1, 1]
    assert set(out["IsReturning"].unique()) <= {0, 1}


def test_preprocessor_shape_and_no_missing():
    df = fake_train()
    df.loc[df.index[0], "ADR"] = np.nan
    df.loc[df.index[1], "MarketSegment"] = None
    pre = build_preprocessor(NUM, CAT).fit(df[NUM + CAT])
    Z = pre.transform(df[NUM + CAT])
    oh = pre.named_steps["ct"].named_transformers_["cat"].named_steps["onehot"]
    n_onehot = len(oh.get_feature_names_out(CAT))
    assert Z.shape == (len(df), len(NUM) + n_onehot)
    assert not np.isnan(Z).any()
    assert Z.shape[1] == len(pre.get_feature_names_out())
    assert any("infrequent" in n for n in oh.get_feature_names_out(CAT))


def test_pca_is_off_by_default_and_optional():
    """PCA is the compared variant of the dimensionality-reduction deliverable, so it
    must not be a hidden default: there has to be a 'without PCA' space to compare."""
    assert CLUSTER_PCA_VAR is None
    df = fake_train()
    full = build_preprocessor(NUM, CAT).fit(df[NUM + CAT])
    assert "pca" not in full.named_steps
    reduced = build_preprocessor(NUM, CAT, pca_var=0.90).fit(df[NUM + CAT])
    Z_full, Z_red = full.transform(df[NUM + CAT]), reduced.transform(df[NUM + CAT])
    assert 2 <= Z_red.shape[1] < Z_full.shape[1]
    assert reduced.named_steps["pca"].explained_variance_ratio_.sum() >= 0.90


def test_numeric_block_is_standardised():
    df = fake_train()
    pre = build_preprocessor(NUM, CAT).fit(df[NUM + CAT])
    Z = pre.transform(df[NUM + CAT])[:, :len(NUM)]       # numeric block comes first
    varying = df[NUM].nunique().values > 1
    assert np.allclose(Z[:, varying].mean(axis=0), 0, atol=1e-6)
    assert np.allclose(Z[:, varying].std(axis=0), 1, atol=1e-6)


def test_auto_weight_equalises_the_two_blocks_and_leaves_numeric_alone():
    df = fake_train()
    unweighted = build_preprocessor(NUM, CAT, cat_weight=1.0).fit(df[NUM + CAT])
    weighted = build_preprocessor(NUM, CAT).fit(df[NUM + CAT])      # cat_weight="auto"
    Z0 = unweighted.transform(df[NUM + CAT])
    Z1 = weighted.transform(df[NUM + CAT])
    n = len(NUM)
    assert np.allclose(Z0[:, :n], Z1[:, :n])                        # numeric untouched
    assert Z1[:, :n].var(axis=0).sum() == pytest.approx(Z1[:, n:].var(axis=0).sum(), rel=1e-6)
    # one-hot columns have variance <= 0.25, so they need scaling UP, never down
    assert weighted.named_steps["weight"].weight_ > 1.0
    sh = weighted.named_steps["weight"].block_shares()
    assert sh["numeric_pct"] == pytest.approx(50.0, abs=1e-6)
    assert sh["categorical_pct"] == pytest.approx(50.0, abs=1e-6)


def test_weight_squares_into_variance():
    """A weight of w scales a block's VARIANCE by w**2 - the trap that made
    {'cat': 0.7} quarter the categorical block instead of balancing it."""
    df = fake_train()
    a = build_preprocessor(NUM, CAT, cat_weight=1.0).fit(df[NUM + CAT])
    b = build_preprocessor(NUM, CAT, cat_weight=0.7).fit(df[NUM + CAT])
    n = len(NUM)
    va = a.transform(df[NUM + CAT])[:, n:].var(axis=0).sum()
    vb = b.transform(df[NUM + CAT])[:, n:].var(axis=0).sum()
    assert vb == pytest.approx(va * 0.7 ** 2, rel=1e-9)


def test_drop_first_makes_the_onehot_block_full_rank():
    """One-hot levels of a variable sum to 1, so with every level kept the design
    matrix is rank-deficient and GMM(covariance_type='full') leans on reg_covar."""
    df = fake_train()
    keep = build_preprocessor(NUM, CAT, drop_first=False).fit(df[NUM + CAT])
    drop = build_preprocessor(NUM, CAT, drop_first=True).fit(df[NUM + CAT])
    Zk, Zd = keep.transform(df[NUM + CAT]), drop.transform(df[NUM + CAT])
    assert Zd.shape[1] == Zk.shape[1] - len(CAT)
    assert np.linalg.matrix_rank(Zk) < Zk.shape[1]       # deficient: levels sum to 1
    assert np.linalg.matrix_rank(Zd) == Zd.shape[1]      # full rank
    assert CLUSTER_DROP_FIRST is False      # every level kept for equal category distances


def test_every_level_kept_gives_equal_distances_between_categories():
    """With drop_first the dropped level sits at the origin: it is w from every other
    level, while two kept levels are w*sqrt(2) apart. Keeping every level makes any two
    different categories exactly w*sqrt(2) apart."""
    df = fake_train()
    pre = build_preprocessor(NUM, ["MarketSegment"], drop_first=False).fit(df[NUM + ["MarketSegment"]])
    Z = pre.transform(df[NUM + ["MarketSegment"]])[:, len(NUM):]
    w = pre.named_steps["weight"].weight_
    rows = np.unique(Z, axis=0)
    d = {round(float(np.linalg.norm(a - b)), 6) for i, a in enumerate(rows) for b in rows[i + 1:]}
    assert d == {round(w * np.sqrt(2), 6)}


def test_block_weight_is_learned_on_fit_rows_only():
    df = fake_train()
    train, val = df.iloc[:400], df.iloc[400:].copy()
    val["MarketSegment"] = val["MarketSegment"].iloc[0]      # no variance in val at all
    pre = build_preprocessor(NUM, CAT).fit(train[NUM + CAT])
    before = pre.named_steps["weight"].weight_
    pre.transform(val[NUM + CAT])
    assert pre.named_steps["weight"].weight_ == before


def test_block_weight_rejects_nonsense_and_handles_empty_blocks():
    Z = np.hstack([np.random.default_rng(0).normal(size=(50, 3)),
                   np.repeat([[1, 0]], 50, axis=0)])        # zero-variance "one-hot"
    with pytest.raises(ValueError):
        CategoricalBlockWeight(3, "balanced").fit(Z)
    with pytest.raises(ValueError):
        CategoricalBlockWeight(3, -1.0).fit(Z)
    with pytest.raises(ValueError):
        CategoricalBlockWeight(99, "auto").fit(Z)
    assert CategoricalBlockWeight(3, "auto").fit(Z).weight_ == 1.0     # cannot equalise
    assert CategoricalBlockWeight(5, "auto").fit(Z).weight_ == 1.0     # no cat columns


def test_space_kwargs_passes_config_through():
    st = settings({"project": {"random_seed": 7},
                   "clustering": {"categorical_weight": 2.5, "onehot_drop_first": False,
                                  "onehot_min_frequency": 0.02, "pca_var": 0.95}})
    assert space_kwargs(None) == {}
    assert space_kwargs(st) == {"pca_var": 0.95, "cat_weight": 2.5, "drop_first": False,
                                "min_frequency": 0.02, "random_state": 7}
    pre = build_preprocessor(NUM, CAT, **space_kwargs(st)).fit(fake_train()[NUM + CAT])
    assert pre.named_steps["weight"].weight_ == 2.5
    assert "pca" in pre.named_steps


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
                 "dbscan_max_largest_pct": 80.0, "max_largest_pct": 80.0,
                 "categorical_weight": CLUSTER_CAT_WEIGHT,
                 "onehot_min_frequency": CLUSTER_MIN_FREQ,
                 "onehot_drop_first": CLUSTER_DROP_FIRST, "pca_var": CLUSTER_PCA_VAR}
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


@pytest.mark.skipif(not (RAW.exists() and SPLIT.exists()),
                    reason="needs data/raw/H2.csv and artifacts/split_indices.csv")
def test_real_data_rows_and_dimensions():
    from src.clustering.common import load_cluster_data
    _, train, val, numeric, categorical = load_cluster_data()
    assert len(train) == 46_867 and len(val) == 15_601     # after the 0-night / ADR<=0 filter
    pre = build_preprocessor(numeric, categorical).fit(train[numeric + categorical])
    Z_val = pre.transform(val[numeric + categorical])
    # 5 numeric + one-hot of MarketSegment/CustomerType, every level kept.
    # Was 17 while IsReturning was a feature: it contributed two redundant columns.
    assert Z_val.shape[1] == 15
    assert not np.isnan(Z_val).any()
    assert pre.named_steps["weight"].weight_ > 1.0
    sh = pre.named_steps["weight"].block_shares()
    assert sh["categorical_pct"] == pytest.approx(50.0, abs=1e-6)


@pytest.mark.skipif(not (RAW.exists() and SPLIT.exists()),
                    reason="needs data/raw/H2.csv and artifacts/split_indices.csv")
def test_real_eval_sample_is_5000_training_rows():
    from src.clustering.common import load_cluster_data
    cfg, train, val, *_ = load_cluster_data()
    st = settings(cfg)
    ev = eval_sample(train, st["seed"], st["eval_sample_size"])
    assert len(ev) == 5_000
    assert set(ev.index) <= set(train.index) and not set(ev.index) & set(val.index)

def test_space_record_reports_the_fitted_space():
    from src.clustering.common import space_record
    df = fake_train()
    pre = build_preprocessor(NUM, CAT).fit(df[NUM + CAT])
    rec = space_record(pre)
    assert rec["space_dims"] == pre.transform(df[NUM + CAT]).shape[1]
    assert rec["onehot_weight"] == pytest.approx(pre.named_steps["weight"].weight_, abs=1e-4)
