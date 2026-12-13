from pathlib import Path

import pandas as pd

from src.data.eda import CONFIG_PATH, load_config, load_h2
from src.data.split import SUMMARY_FILE, clean_rows, load_split
from src.features.feature_lists import add_engineered_features

SPLIT_NAMES = ("train", "val", "test")
TARGET = "IsCanceled"
RATE_TOLERANCE = 1e-4      # summary file stores rates rounded to 4 decimals


def load_classification_frames(cfg: dict, summary_file: Path = SUMMARY_FILE
                               ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, val, test) with raw + engineered columns, after the integrity check."""
    raw = load_h2(Path(cfg["paths"]["raw_data"]))
    cleaned = clean_rows(raw, cfg["data"]["max_valid_adr"])
    df = add_engineered_features(cleaned)
    train, val, test = load_split(df)
    check_split_integrity({"train": train, "val": val, "test": test}, summary_file)
    return train, val, test


def check_split_integrity(frames: dict[str, pd.DataFrame], summary_file: Path) -> None:
    """Fail hard if the frames do not match the committed split summary.

    Catches: a different library version (different split), a stale
    artifacts/split_indices.csv, or a changed cleaning rule."""
    expected = pd.read_csv(summary_file, index_col="split")
    for name in SPLIT_NAMES:
        rows = len(frames[name])
        rate = float(frames[name][TARGET].mean())
        exp_rows = int(expected.loc[name, "rows"])
        exp_rate = float(expected.loc[name, "cancel_rate"])
        if rows != exp_rows:
            raise RuntimeError(f"{name}: {rows} rows, expected {exp_rows} "
                               f"(re-run: python -m src.data.split, and check library versions)")
        if abs(rate - exp_rate) > RATE_TOLERANCE:
            raise RuntimeError(f"{name}: cancel rate {rate:.4f}, expected {exp_rate:.4f}")

    ids = {name: set(frames[name].index) for name in SPLIT_NAMES}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = ids[a] & ids[b]
        if shared:
            raise RuntimeError(f"{len(shared)} row IDs are in both {a} and {b}")


def main() -> None:
    cfg = load_config(CONFIG_PATH)
    frames = dict(zip(SPLIT_NAMES, load_classification_frames(cfg)))
    for name, frame in frames.items():
        print(f"{name:5s} rows={len(frame):>6}  cancel_rate={frame[TARGET].mean():.4f}  "
              f"columns={frame.shape[1]}")
    print("Split integrity OK (matches outputs/split/split_summary.csv, no shared row IDs)")


if __name__ == "__main__":
    main()