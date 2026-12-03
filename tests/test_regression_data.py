"""
Tests for src/regression/data.py.
Run from project root:  python -m pytest tests/test_regression_data.py -q

All tests use the real data/raw/H2.csv and artifacts/split_indices.csv and are
skipped if either file is missing. Tampered split files are written to a pytest
temporary folder; the real split file is only read.
"""
from pathlib import Path

import pandas as pd
import pytest

from src.data.eda import load_config, load_h2
from src.data.split import SPLIT_FILE, clean_rows, twin_groups
from src.regression.data import check_split_artifact, load_regression_frames

RAW = Path("data/raw/H2.csv")

pytestmark = pytest.mark.skipif(
    not (RAW.exists() and SPLIT_FILE.exists()),
    reason="needs data/raw/H2.csv and artifacts/split_indices.csv "
           "(run: python -m src.data.split)")


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def labels():
    return pd.read_csv(SPLIT_FILE, index_col="row_id")["split"]


def _write(labels: pd.Series, folder: Path) -> Path:
    path = folder / "split_indices.csv"
    labels.rename_axis("row_id").to_csv(path)
    return path


def test_real_split_passes(cfg):
    report = check_split_artifact(cfg).set_index("split")
    assert report["rows"].to_dict() == {"train": 47_496, "val": 15_833, "test": 15_833}


def test_missing_row_id_fails(cfg, labels, tmp_path):
    path = _write(labels.iloc[1:], tmp_path)
    with pytest.raises(ValueError, match="do not match"):
        check_split_artifact(cfg, split_file=path)


def test_duplicated_row_id_fails(cfg, labels, tmp_path):
    path = _write(pd.concat([labels, labels.iloc[:1]]), tmp_path)
    with pytest.raises(ValueError, match="more than once"):
        check_split_artifact(cfg, split_file=path)


def test_wrong_counts_fail(cfg, labels, tmp_path):
    bad = labels.copy()
    bad.loc[bad[bad == "train"].index[0]] = "val"
    with pytest.raises(ValueError, match="row counts"):
        check_split_artifact(cfg, split_file=_write(bad, tmp_path))


def test_twins_in_different_splits_fail(cfg, labels, tmp_path):
    """Swap one train twin with one val row, so the counts stay correct."""
    df = clean_rows(load_h2(RAW), cfg["data"]["max_valid_adr"])
    groups = twin_groups(df)
    size = groups.map(groups.value_counts())
    aligned = labels.loc[df.index]
    train_twin = df.index[(size > 1) & (aligned == "train")][0]
    val_single = df.index[(size == 1) & (aligned == "val")][0]
    bad = labels.copy()
    bad.loc[train_twin], bad.loc[val_single] = "val", "train"
    with pytest.raises(RuntimeError, match="twin groups"):
        check_split_artifact(cfg, split_file=_write(bad, tmp_path))


def test_loader_returns_only_train_and_val(cfg, labels):
    train, val = load_regression_frames(cfg)
    assert set(train.index) == set(labels[labels == "train"].index)
    assert set(val.index) == set(labels[labels == "val"].index)
    assert {"TotalNights", "ArrivalDayOfWeek", "HasCompany"} <= set(train.columns)
