from pathlib import Path
import pandas as pd
import pytest
from src.data.eda import load_config, load_h2
from src.data.split import SPLIT_FILE, clean_rows, twin_groups
from src.regression.data import (check_split_artifact, integrity_report, load_regression_frames,
                                 load_test_frame)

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


def _paid_ids(cfg, labels, split):
    df = clean_rows(load_h2(RAW), cfg["data"]["max_valid_adr"])
    return set(labels[labels == split].index) & set(df.index[df["ADR"] != 0])


def test_loader_returns_only_train_and_val(cfg, labels):
    train, val = load_regression_frames(cfg)
    assert set(train.index) == _paid_ids(cfg, labels, "train")
    assert set(val.index) == _paid_ids(cfg, labels, "val")
    assert {"TotalNights", "ArrivalDayOfWeek", "HasCompany"} <= set(train.columns)


def test_test_loader_returns_only_test_rows(cfg, labels):
    test = load_test_frame(cfg)
    assert set(test.index) == _paid_ids(cfg, labels, "test")
    assert not set(test.index) & set(labels[labels != "test"].index)
    assert {"TotalNights", "ArrivalDayOfWeek", "HasCompany"} <= set(test.columns)


def test_only_final_eval_uses_the_test_loader():
    """A guard against accidents: no other src module may mention the test loader."""
    users = {p.as_posix() for p in Path("src").rglob("*.py")
             if "load_test_frame" in p.read_text(encoding="utf-8")}
    assert users - {"src/regression/final_eval.py"} == {"src/regression/data.py"}


def test_expected_counts_come_from_the_summary_file(cfg, tmp_path):
    summary = tmp_path / "split_summary.csv"
    pd.DataFrame({"split": ["train", "val", "test"],
                  "rows": [47_495, 15_834, 15_833]}).to_csv(summary, index=False)
    with pytest.raises(ValueError, match="row counts"):
        check_split_artifact(cfg, summary_file=summary)


def test_missing_summary_file_fails(cfg, tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m src.data.split"):
        check_split_artifact(cfg, summary_file=tmp_path / "nope.csv")


def test_integrity_report_shows_counts_before_and_after_the_adr_filter(cfg):
    report = integrity_report(cfg).set_index("split")
    train, val = load_regression_frames(cfg)
    after = {"train": len(train), "val": len(val), "test": len(load_test_frame(cfg))}
    assert report["split_rows"].to_dict() == {"train": 47_496, "val": 15_833, "test": 15_833}
    assert report["regression_rows_adr_positive"].to_dict() == after
    assert (report["zero_adr_rows_removed"]
            == report["split_rows"] - report["regression_rows_adr_positive"]).all()


def test_report_order_is_train_val_test(cfg):
    assert check_split_artifact(cfg)["split"].tolist() == ["train", "val", "test"]
