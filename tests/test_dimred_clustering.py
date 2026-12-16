import numpy as np
import pytest

from src.evaluation.dimred_clustering import (ALGORITHMS, SHARES, cancel_spread_pp, compare,
                                              fit_labels, make_spaces, plot_variance,
                                              variance_table)
from src.features.dim_reduction import components_for, explained_variance_table

SEED = 42


def blobs(n_per: int = 120, d: int = 6, seed: int = 0):
    """Three separated groups in d dimensions, with two near-dead directions so PCA has
    something to drop (like the rare one-hot levels in the real space)."""
    rng = np.random.default_rng(seed)
    centres = np.zeros((3, d))
    centres[0, 0], centres[1, 0], centres[2, 1] = -6.0, 6.0, 7.0
    Z = np.vstack([c + rng.normal(0, 0.6, (n_per, d)) for c in centres])
    Z[:, -2:] *= 0.01                                   # almost no variance left here
    return Z


@pytest.fixture(scope="module")
def data():
    Z = blobs()
    rng = np.random.default_rng(1)
    pos = np.sort(rng.choice(len(Z), 150, replace=False))
    cancel = (np.arange(len(Z)) % 3 == 0).astype(int)    # a planted, uneven outcome
    return Z, pos, cancel


# ----------------------------------------------------------------- variance table
def test_variance_table_is_a_proper_cumulative_curve(data):
    Z, *_ = data
    t = variance_table(Z, SEED)
    assert len(t) == Z.shape[1]
    assert list(t["component"]) == list(range(1, Z.shape[1] + 1))
    assert np.all(np.diff(t["cumulative"]) >= -1e-12)            # never decreases
    assert t["cumulative"].iloc[-1] == pytest.approx(1.0)
    assert np.all(np.diff(t["explained_variance_ratio"]) <= 1e-12)  # sorted descending


def test_components_for_matches_the_curve(data):
    Z, *_ = data
    t = variance_table(Z, SEED)
    for share in SHARES:
        k = components_for(t, share)
        assert t["cumulative"].iloc[k - 1] >= share
        if k > 1:
            assert t["cumulative"].iloc[k - 2] < share           # k is the SMALLEST such


# ----------------------------------------------------------------- the spaces
def test_make_spaces_reports_dimensions_and_variance_kept(data):
    Z, *_ = data
    t = variance_table(Z, SEED)
    sp = make_spaces(Z, t, SEED)
    assert set(sp) == {"none", "pca90", "pca95"}
    Z0, d0, kept0 = sp["none"]
    assert Z0 is Z and d0 == Z.shape[1] and kept0 == 100.0
    for share in SHARES:
        Zr, d, kept = sp[f"pca{int(share * 100)}"]
        assert Zr.shape == (len(Z), d) and d <= Z.shape[1]
        assert kept >= share * 100 and kept <= 100.0
    assert sp["pca90"][1] <= sp["pca95"][1]                      # 95% needs at least as many


# ----------------------------------------------------------------- fitting
@pytest.mark.parametrize("name", ALGORITHMS)
def test_fit_labels_labels_every_row(data, name):
    Z, pos, _ = data
    labels, params, secs = fit_labels(name, Z, pos, SEED)
    assert len(labels) == len(Z) and secs >= 0 and params
    assert labels.min() >= (-1 if name in ("dbscan", "hdbscan") else 0)


def test_dbscan_eps_is_re_derived_per_space_not_carried_over(data):
    """eps is an absolute distance: PCA rescales every distance, so reusing one space's
    eps in another is meaningless. Each space must get its own knee."""
    Z, pos, _ = data
    t = variance_table(Z, SEED)
    sp = make_spaces(Z, t, SEED)
    eps = {}
    for tag, (Zs, d, _) in sp.items():
        _, params, _ = fit_labels("dbscan", Zs, pos, SEED)
        eps[tag] = float(params.split("eps=")[1].split()[0])
        assert f"min_samples={2 * d}" in params                  # 2 x dimensions
    assert len(set(eps.values())) > 1, f"eps identical across spaces: {eps}"


def test_agglomerative_is_fitted_on_the_sample_but_labels_all_rows(data):
    Z, pos, _ = data
    labels, params, _ = fit_labels("agglomerative", Z, pos, SEED)
    assert f"fitted on {len(pos):,} sampled rows" in params
    assert len(labels) == len(Z)
    assert len(np.unique(labels)) >= 2


# ----------------------------------------------------------------- profiling helper
def test_cancel_spread_is_the_gap_between_the_extreme_clusters():
    labels = np.array([0] * 10 + [1] * 10)
    cancel = np.array([1] * 10 + [0] * 10)               # 100% vs 0%
    assert cancel_spread_pp(labels, cancel) == pytest.approx(100.0)
    assert np.isnan(cancel_spread_pp(np.zeros(20, int), cancel))      # one cluster


def test_cancel_spread_ignores_dbscan_noise():
    """-1 is "unassigned", not a segment, so it must not set either extreme. Here the
    two real clusters sit 20pp apart while the noise rows are at 0% - counting them
    would report 100pp."""
    labels = np.array([-1] * 10 + [0] * 5 + [1] * 5)
    cancel = np.array([0] * 10 + [1] * 5 + [1, 1, 1, 1, 0])
    assert cancel_spread_pp(labels, cancel) == pytest.approx(20.0)


# ----------------------------------------------------------------- the comparison
@pytest.fixture(scope="module")
def result(data):
    Z, pos, cancel = data
    res, table = compare(Z, pos, cancel, SEED)
    return res, table, Z


def test_comparison_has_one_row_per_algorithm_and_space(result):
    res, _, _ = result
    assert len(res) == len(ALGORITHMS) * (1 + len(SHARES))
    assert set(res["features"]) == {"none", "pca90", "pca95"}
    assert set(res["algorithm"]) == set(ALGORITHMS)
    assert not res["params"].eq("").any()


def test_full_space_row_is_its_own_reference(result):
    """For features='none' the two scorings are the same measurement, and the labelling
    is compared against itself, so ARI must be exactly 1."""
    res, _, _ = result
    base = res[res["features"] == "none"]
    assert np.allclose(base["ari_vs_none"], 1.0)
    for col in ("silhouette", "davies_bouldin", "calinski_harabasz"):
        assert np.allclose(base[f"{col}_own"], base[f"{col}_full"])


def test_reduced_rows_run_on_fewer_dimensions(result):
    res, _, Z = result
    for tag in ("pca90", "pca95"):
        sub = res[res["features"] == tag]
        assert (sub["n_model_inputs"] < Z.shape[1]).all()
        assert (sub["variance_kept_pct"] < 100.0).all()
        assert (sub["ari_vs_none"] <= 1.0).all()


def test_metrics_are_reported_in_both_spaces(result):
    """The whole point of the table: a PCA row carries a score in its own space AND in
    the common one, because the two are not interchangeable."""
    res, _, _ = result
    for col in ("silhouette", "davies_bouldin", "calinski_harabasz"):
        assert f"{col}_own" in res.columns and f"{col}_full" in res.columns
    reduced = res[res["features"] != "none"]
    assert not np.allclose(reduced["silhouette_own"], reduced["silhouette_full"])


def test_plot_variance_writes_a_file(result, tmp_path):
    _, table, _ = result
    path = tmp_path / "pca.png"
    plot_variance(table, {s: components_for(table, s) for s in SHARES}, path)
    assert path.exists() and path.stat().st_size > 1000


# ----------------------------------------------------------------- the guard
def test_explained_variance_table_refuses_a_preprocessor_that_already_reduces(monkeypatch):
    """The bug this guard exists for: PCA fitted on an already-PCA'd space reports a
    handful of components explaining ~100% of a variance that is itself PCA output,
    which is not the deliverable the spec asks for."""
    import src.features.dim_reduction as dr
    from src.features.feature_lists import add_engineered_features, select_features
    from src.features.preprocess import build_clustering_preprocessor
    from tests.fakes import fake_raw_bookings

    raw = add_engineered_features(fake_raw_bookings(200, seed=3))
    X, _ = select_features(raw, "clustering")
    num = [c for c in X.columns if X[c].dtype.kind in "ifb"]
    cat = [c for c in X.columns if c not in num]

    # the real builder, asked for a reducing space: the step it adds is the one the
    # guard looks for, so the two halves of this cannot drift apart.
    reducing = build_clustering_preprocessor(num, cat, pca_var=0.90)
    assert "pca" in reducing.named_steps
    assert "pca" not in build_clustering_preprocessor(num, cat, pca_var=None).named_steps

    monkeypatch.setattr(dr, "build_preprocessor", lambda task, strict=False: reducing)
    with pytest.raises(ValueError, match="already contains a PCA step"):
        dr.explained_variance_table("clustering", X, SEED)


def test_explained_variance_table_still_works_on_the_shipped_clustering_space():
    """The guard must not fire on the space the project actually uses (pca_var: null)."""
    from src.features.feature_lists import add_engineered_features, select_features
    from tests.fakes import fake_raw_bookings

    X, _ = select_features(add_engineered_features(fake_raw_bookings(200, seed=4)),
                           "clustering")
    t = explained_variance_table("clustering", X, SEED)
    assert len(t) > 1 and t["cumulative"].iloc[-1] == pytest.approx(1.0)

def test_agglomerative_sample_rows_keep_their_hierarchy_labels(data):
    from src.clustering.algorithms import make_model
    Z, pos, _ = data
    labels, _, _ = fit_labels("agglomerative", Z, pos, SEED)
    assert np.array_equal(labels[pos], make_model("agglomerative", SEED).fit_predict(Z[pos]))
