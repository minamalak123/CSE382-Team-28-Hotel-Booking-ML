"""
Tests for Omar's classification model modules (random_forest.py, knn.py).

Runs on fake H2-shaped data from tests/fakes.py, so no real data is needed.
Checks the agreed module shape, that every search-space value is accepted,
and that no leak column or the target reaches the model.

Complexity: each fit is on ~400 fake rows; the whole file runs in a few seconds.
"""
import json

import pytest
from sklearn.pipeline import Pipeline

from src.classification.models import knn, random_forest
from src.features.feature_lists import (COLUMN_DECISIONS, add_engineered_features,
                                        select_features)
from tests.fakes import fake_raw_bookings

MODULES = [random_forest, knn]
SEED = 42
LEAKS = {col for col, (tier, _) in COLUMN_DECISIONS.items() if tier in ("leak", "dropped")}
UNCERTAIN = {col for col, (tier, _) in COLUMN_DECISIONS.items() if tier == "uncertain"}


@pytest.fixture(scope="module")
def data():
    """Fake bookings with engineered columns, split into X and y."""
    df = add_engineered_features(fake_raw_bookings(n_unique=200, seed=0))
    return select_features(df, "classification")


def used_columns(pipe: Pipeline) -> set[str]:
    """Raw columns the fitted preprocessor actually feeds to the model."""
    cols = set()
    for name, _, columns in pipe.named_steps["prep"].transformers_:
        if name != "remainder":
            cols |= set(columns)
    return cols


@pytest.mark.parametrize("module", MODULES, ids=lambda m: m.NAME)
def test_module_has_agreed_shape(module):
    assert isinstance(module.NAME, str) and module.NAME
    assert isinstance(module.SEARCH_SPACE, dict) and module.SEARCH_SPACE
    assert isinstance(module.N_ITER, int) and module.N_ITER > 0
    assert isinstance(module.build(SEED), Pipeline)


@pytest.mark.parametrize("module", MODULES, ids=lambda m: m.NAME)
def test_search_space_keys_target_the_model_step(module):
    params = module.build(SEED).get_params()
    for key in module.SEARCH_SPACE:
        assert key.startswith("model__"), key
        assert key in params, f"{key} is not a parameter of the pipeline"


@pytest.mark.parametrize("module", MODULES, ids=lambda m: m.NAME)
def test_search_space_is_json_safe_lists(module):
    for key, values in module.SEARCH_SPACE.items():
        assert isinstance(values, list) and values, key
    json.dumps(module.SEARCH_SPACE)


@pytest.mark.parametrize("module", MODULES, ids=lambda m: m.NAME)
def test_n_iter_not_larger_than_the_grid(module):
    grid_size = 1
    for values in module.SEARCH_SPACE.values():
        grid_size *= len(values)
    assert module.N_ITER <= grid_size


@pytest.mark.parametrize("module", MODULES, ids=lambda m: m.NAME)
def test_baseline_fits_and_predicts_probabilities(module, data):
    X, y = data
    pipe = module.build(SEED).fit(X, y)
    proba = pipe.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert set(pipe.predict(X)) <= {0, 1}


@pytest.mark.parametrize("module", MODULES, ids=lambda m: m.NAME)
def test_every_search_value_is_accepted(module, data):
    """Fit once per value, so tune.py can never crash on a bad option."""
    X, y = data
    for key, values in module.SEARCH_SPACE.items():
        for value in values:
            module.build(SEED).set_params(**{key: value}).fit(X, y)


@pytest.mark.parametrize("module", MODULES, ids=lambda m: m.NAME)
def test_no_leak_or_target_reaches_the_model(module, data):
    X, y = data
    cols = used_columns(module.build(SEED).fit(X, y))
    assert not cols & LEAKS
    assert "IsCanceled" not in cols


@pytest.mark.parametrize("module", MODULES, ids=lambda m: m.NAME)
def test_strict_drops_the_uncertain_columns(module, data):
    X, y = data
    default_cols = used_columns(module.build(SEED).fit(X, y))
    strict_cols = used_columns(module.build(SEED, strict=True).fit(X, y))
    assert UNCERTAIN <= default_cols
    assert not strict_cols & UNCERTAIN


def test_random_forest_is_reproducible(data):
    X, y = data
    p1 = random_forest.build(SEED).fit(X, y).predict_proba(X)
    p2 = random_forest.build(SEED).fit(X, y).predict_proba(X)
    assert (p1 == p2).all()
