from pathlib import Path

import pandas as pd

from src.data.eda import CONFIG_PATH, load_config, load_h2
from src.data.split import (SPLIT_FILE, SUMMARY_FILE, check_no_overlap, clean_rows,
                            load_split)
from src.features.feature_lists import add_engineered_features

REPORT_FILE = Path("outputs/regression/diagnostics/split_integrity.csv")


def _load_clean(cfg: dict) -> pd.DataFrame:
    return clean_rows(load_h2(Path(cfg["paths"]["raw_data"])), cfg["data"]["max_valid_adr"])


def _expected_rows(summary_file: Path) -> dict:
    """Row count per split, as recorded by split.py when it made the split."""
    if not summary_file.exists():
        raise FileNotFoundError(f"{summary_file} not found (run: python -m src.data.split)")
    return pd.read_csv(summary_file, index_col="split")["rows"].to_dict()


def _check(df: pd.DataFrame, split_file: Path, summary_file: Path) -> pd.DataFrame:
    labels = pd.read_csv(split_file, index_col="row_id")["split"]

    if labels.index.has_duplicates:
        n = int(labels.index.duplicated().sum())
        raise ValueError(f"{split_file}: {n} row IDs appear more than once")

    missing, extra = df.index.difference(labels.index), labels.index.difference(df.index)
    if len(missing) or len(extra):
        raise ValueError(f"{split_file}: row IDs do not match the cleaned data "
                         f"({len(missing)} missing, {len(extra)} unknown)")

    counts, expected = labels.value_counts().to_dict(), _expected_rows(summary_file)
    if counts != expected:
        raise ValueError(f"{split_file}: row counts {counts}, expected {expected}")

    check_no_overlap(df, labels.loc[df.index])
    return pd.DataFrame([{"split": s, "rows": counts[s], "expected_rows": expected[s]}
                         for s in ("train", "val", "test")])


def check_split_artifact(cfg: dict, split_file: Path = SPLIT_FILE,
                         summary_file: Path = SUMMARY_FILE) -> pd.DataFrame:
    return _check(_load_clean(cfg), split_file, summary_file)


def _load_checked_split(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = _load_clean(cfg)
    _check(df, SPLIT_FILE, SUMMARY_FILE)
    # The ADR task covers paid bookings only: zero-ADR rows leave all three splits,
    # after the split is checked, so no row changes split.
    parts = load_split(add_engineered_features(df))
    return tuple(part[part["ADR"] != 0] for part in parts)


def load_regression_frames(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, val, _ = _load_checked_split(cfg)
    return train, val


def load_test_frame(cfg: dict) -> pd.DataFrame:
    return _load_checked_split(cfg)[2]


def integrity_report(cfg: dict) -> pd.DataFrame:
    """Shared split counts (before the ADR filter) next to the ADR-task counts (after it)."""
    report = check_split_artifact(cfg).rename(
        columns={"rows": "split_rows", "expected_rows": "split_expected_rows"})
    counts = dict(zip(("train", "val", "test"), map(len, _load_checked_split(cfg))))
    report["regression_rows_adr_positive"] = report["split"].map(counts)
    report["zero_adr_rows_removed"] = report["split_rows"] - report["regression_rows_adr_positive"]
    return report


def main() -> None:
    report = integrity_report(load_config(CONFIG_PATH))
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(REPORT_FILE, index=False)
    print(report.to_string(index=False))
    print("total before the ADR filter:", report["split_rows"].sum(),
          "| after (regression):", report["regression_rows_adr_positive"].sum())
    print(f"Split OK -> {REPORT_FILE}")


if __name__ == "__main__":
    main()
