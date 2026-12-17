from pathlib import Path

import numpy as np
import pandas as pd

from src.data.eda import CONFIG_PATH, load_config
from src.data.split import make_groups
from src.features.feature_lists import get_feature_lists
from src.regression.data import load_regression_frames

OUT_DIR = Path("outputs/regression/diagnostics")
QUANTILES = {"p10": 0.10, "p25": 0.25, "p50": 0.50, "p75": 0.75, "p90": 0.90}


def _inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Only the model's input columns: ADR and every other column are not read."""
    fl = get_feature_lists("regression")
    return df[fl["numeric"] + fl["categorical"]]


def _joint_groups(train: pd.DataFrame, val: pd.DataFrame):
    """One group id per distinct input vector, shared by train and val rows."""
    X = pd.concat([_inputs(train), _inputs(val)], ignore_index=True)
    ids = make_groups(X).to_numpy()
    return ids[:len(train)], ids[len(train):]


def adr_gaps(train: pd.DataFrame, val: pd.DataFrame) -> pd.Series:
    """|val ADR - mean train ADR of the same feature vector|, for matched val rows only."""
    tr, va = _joint_groups(train, val)
    train_mean = train["ADR"].groupby(tr).mean()                  # train rows only
    hit = np.isin(va, train_mean.index)
    gaps = np.abs(val["ADR"].to_numpy()[hit] - train_mean.loc[va[hit]].to_numpy())
    return pd.Series(gaps, index=val.index[hit], name="abs_adr_gap")


def matched_mask(train: pd.DataFrame, val: pd.DataFrame) -> pd.Series:
    """True for val rows whose inputs equal those of at least one train row (ADR not needed)."""
    tr, va = _joint_groups(train, val)
    return pd.Series(np.isin(va, tr), index=val.index, name="matched")


def _gap_stats(gaps: np.ndarray) -> dict:
    keys = ["mean", *QUANTILES, "max", "share_below_1", "share_below_5"]
    if not gaps.size:
        return dict.fromkeys(keys, np.nan)
    return {"mean": float(gaps.mean()),
            **{k: float(np.quantile(gaps, q)) for k, q in QUANTILES.items()},
            "max": float(gaps.max()),
            "share_below_1": float((gaps < 1).mean()),
            "share_below_5": float((gaps < 5).mean())}


def feature_overlap(train: pd.DataFrame, val: pd.DataFrame):
    gaps = adr_gaps(train, val)
    _, va = _joint_groups(train, val)
    matched = matched_mask(train, val).to_numpy()
    n = int(matched.sum())
    summary = pd.DataFrame([{"val_rows": len(val), "matched_rows": n,
                             "matched_pct": 100 * n / len(val),
                             "matched_vectors": len(np.unique(va[matched]))}])
    return summary, pd.DataFrame([_gap_stats(gaps.to_numpy())])


def main() -> None:
    train, val = load_regression_frames(load_config(CONFIG_PATH))
    summary, gaps = feature_overlap(train, val)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT_DIR / "feature_overlap.csv", index=False)
    gaps.to_csv(OUT_DIR / "feature_overlap_delta_adr.csv", index=False)
    print(summary.to_string(index=False))
    print(gaps.to_string(index=False))


if __name__ == "__main__":
    main()