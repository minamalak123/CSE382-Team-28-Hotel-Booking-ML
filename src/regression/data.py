from pathlib import Path

import pandas as pd

from src.data.eda import CONFIG_PATH, load_config, load_h2
from src.data.split import SPLIT_FILE, check_no_overlap, clean_rows, load_split
from src.features.feature_lists import add_engineered_features

EXPECTED_ROWS = {"train": 47_496, "val": 15_833, "test": 15_833}
REPORT_FILE = Path("outputs/regression/diagnostics/split_integrity.csv")


def _load_clean(cfg: dict) -> pd.DataFrame:
    return clean_rows(load_h2(Path(cfg["paths"]["raw_data"])), cfg["data"]["max_valid_adr"])


def _check(df: pd.DataFrame, split_file: Path) -> pd.DataFrame:
    labels = pd.read_csv(split_file, index_col="row_id")["split"]

    if labels.index.has_duplicates:
        n = int(labels.index.duplicated().sum())
        raise ValueError(f"{split_file}: {n} row IDs appear more than once")

    # load_split() would silently drop rows that are missing from the split file
    missing, extra = df.index.difference(labels.index), labels.index.difference(df.index)
    if len(missing) or len(extra):
        raise ValueError(f"{split_file}: row IDs do not match the cleaned data "
                         f"({len(missing)} missing, {len(extra)} unknown)")

    counts = labels.value_counts().to_dict()
    if counts != EXPECTED_ROWS:
        raise ValueError(f"{split_file}: row counts {counts}, expected {EXPECTED_ROWS}")

    check_no_overlap(df, labels.loc[df.index])  
    return pd.DataFrame([{"split": s, "rows": counts[s], "expected_rows": n}
                         for s, n in EXPECTED_ROWS.items()])


def check_split_artifact(cfg: dict, split_file: Path = SPLIT_FILE) -> pd.DataFrame:
    """Check the saved split against the cleaned data (diagnostic D1).
    Returns one row per split: split, rows, expected_rows."""
    return _check(_load_clean(cfg), split_file)


def load_regression_frames(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    
    df = _load_clean(cfg)
    _check(df, SPLIT_FILE)
    train, val, _ = load_split(add_engineered_features(df))
    return train, val


def main() -> None:
    report = check_split_artifact(load_config(CONFIG_PATH))
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(REPORT_FILE, index=False)
    print(report.to_string(index=False))
    print("total:", report["rows"].sum())
    print(f"Split OK -> {REPORT_FILE}")


if __name__ == "__main__":
    main()
