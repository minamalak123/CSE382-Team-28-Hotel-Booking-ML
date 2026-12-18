"""
Tests for src/classification/interpretation.py on fake data (no real data, no test split).

Complexity: KNN and Logistic Regression on ~400 fake rows, 2 permutation repeats; a few seconds.
"""
import json

import numpy as np
import pandas as pd
import pytest

from src.classification import interpretation as interp
from src.features.feature_lists import add_engineered_features
from tests.fakes import fake_raw_bookings

CFG = {"project": {"random_seed": 42}}


@pytest.fixture
def frames():
    df = add_engineered_features(fake_raw_bookings(n_unique=200, seed=0)).reset_index(drop=True)
    cut = int(len(df) * 0.7)
    return df.iloc[:cut], df.iloc[cut:]


@pytest.fixture
def results_dir(tmp_path):
    (tmp_path / "tuning").mkdir()
    (tmp_path / "final").mkdir()
    best = {"knn": {"model__n_neighbors": 7}, "logistic_regression": {"model__C": 0.1}}
    for name, params in best.items():
        (tmp_path / "tuning" / f"{name}_best.json").write_text(json.dumps({"best_params": params}))
    (tmp_path / "final" / "selection_frozen.json").write_text(json.dumps({"model": "knn", "val_f1": 0.5}))
    return tmp_path


def test_missing_selection_fails(tmp_path):
    with pytest.raises(FileNotFoundError, match="select"):
        interp.load_selection(tmp_path)


def test_lead_time_bins_edges():
    bins = interp.lead_time_bins(pd.Series([0, 7, 8, 30, 31, 365, 366]))
    assert list(bins.astype(str)) == ["0-7", "0-7", "8-30", "8-30", "31-90", "181-365", ">365"]


def test_error_by_group_counts():
    frame = pd.DataFrame({"g": ["a", "a", "b", "b", "b"]})
    y = pd.Series([1, 0, 1, 1, 0])
    pred = [1, 1, 0, 1, 0]
    out = interp.error_by_group(frame, y, pred, "g").set_index("group")
    assert out.loc["a", "n"] == 2 and out.loc["a", "error_rate"] == 0.5
    assert out.loc["a", "false_positives"] == 1 and out.loc["a", "false_negatives"] == 0
    assert out.loc["b", "false_negatives"] == 1
    assert out.loc["b", "error_rate"] == pytest.approx(1 / 3)


def test_run_writes_everything_and_uses_the_selected_model(frames, results_dir):
    train, val = frames
    out = interp.run(CFG, train, val, results_dir, n_repeats=2)
    assert out["model"] == "knn"
    folder = results_dir / "interpretation"
    for stem in ("permutation_importance", "logreg_coefficients", "error_by_group"):
        assert (folder / f"{stem}.csv").exists()
        assert (folder / f"{stem}.png").stat().st_size > 0
    assert len(out["importance"]) == 27
    assert out["importance"]["f1_drop_mean"].is_monotonic_decreasing
    assert out["coefficients"]["abs_coefficient"].is_monotonic_decreasing


def test_error_groups_cover_every_val_row(frames, results_dir):
    train, val = frames
    out = interp.run(CFG, train, val, results_dir, n_repeats=2)
    for column, part in out["errors"].groupby("column"):
        assert part["n"].sum() == len(val), column
    assert set(out["errors"]["column"]) == set(interp.GROUP_COLUMNS)


def test_overall_error_matches_rebuilt_predictions(frames, results_dir):
    train, val = frames
    out = interp.run(CFG, train, val, results_dir, n_repeats=2)
    errors = out["errors"][out["errors"]["column"] == "DepositType"]
    weighted = float(np.average(errors["error_rate"], weights=errors["n"]))
    assert weighted == pytest.approx(out["overall_error"])


def test_tiny_groups_are_not_plotted_but_kept_in_the_table():
    table = pd.DataFrame({"column": ["g", "g"], "group": ["big", "tiny"], "n": [500, 1],
                          "error_rate": [0.1, 1.0]})
    assert list(interp.plottable(table)["group"]) == ["big"]
    assert len(table) == 2
