import argparse
import json
import math
import platform
import warnings
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import xgboost

from src.classification.baseline import TASK, output_dirs
from src.classification.data import load_classification_frames
from src.classification.final import read_selection, rebuild_tuned_pipeline
from src.data.eda import CONFIG_PATH, MONTH_ORDER, load_config
from src.features.feature_lists import (COLUMN_DECISIONS, ENGINEERED, add_engineered_features,
                                        get_feature_lists, select_features)

ARTIFACT_NAME = "final_pipeline.joblib"
META_NAME = "final_meta.json"
NULLABLE_FIELDS = ("Agent", "Company")
FEATURES = get_feature_lists(TASK)["numeric"] + get_feature_lists(TASK)["categorical"]
REQUIRED_FIELDS = sorted((set(FEATURES) - set(ENGINEERED)) | {"ArrivalDateYear", "Company"})
TEXT_FIELDS = sorted((set(get_feature_lists(TASK)["categorical"]) - set(ENGINEERED)) | {"Company"})
NUMERIC_FIELDS = sorted(set(REQUIRED_FIELDS) - set(TEXT_FIELDS))
FORBIDDEN_FIELDS = sorted({c for c, (tier, _) in COLUMN_DECISIONS.items() if tier == "leak"}
                          | {get_feature_lists(TASK)["target"]})

EXAMPLE_BOOKING = {
    "LeadTime": 120, "ArrivalDateYear": 2017, "ArrivalDateMonth": "August",
    "ArrivalDateDayOfMonth": 15, "StaysInWeekendNights": 2, "StaysInWeekNights": 3,
    "Adults": 2, "Children": 0, "Babies": 0, "Meal": "BB", "Country": "PRT",
    "MarketSegment": "Online TA", "DistributionChannel": "TA/TO", "IsRepeatedGuest": 0,
    "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 0, "ReservedRoomType": "A",
    "DepositType": "No Deposit", "Agent": "9", "Company": None, "DaysInWaitingList": 0,
    "CustomerType": "Transient", "ADR": 110.0, "TotalOfSpecialRequests": 1,
}


def validate_booking(booking: dict) -> pd.DataFrame:
    """Check the 24 raw fields and return them as a one-row frame (raw H2 column names)."""
    if not isinstance(booking, dict):
        raise TypeError("booking must be a dict of field -> value")
    leaky = sorted(set(booking) & set(FORBIDDEN_FIELDS))
    if leaky:
        raise ValueError(f"Fields not allowed {leaky}: they are only known after the prediction "
                         f"point (booking confirmation) or are the answer itself")
    unknown = sorted(set(booking) - set(REQUIRED_FIELDS))
    if unknown:
        raise ValueError(f"Unknown fields {unknown}. Expected: {REQUIRED_FIELDS}")
    missing = sorted(set(REQUIRED_FIELDS) - set(booking))
    if missing:
        raise ValueError(f"Missing fields {missing}")

    row = {}
    for field in NUMERIC_FIELDS:
        value = booking[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{field} must be a number, got {value!r}")
        if value < 0:
            raise ValueError(f"{field} must be >= 0, got {value}")
        row[field] = value
    for field in TEXT_FIELDS:
        value = booking[field]
        if value is None and field in NULLABLE_FIELDS:
            row[field] = float("nan")
        elif isinstance(value, int) and not isinstance(value, bool) and field in NULLABLE_FIELDS:
            row[field] = str(value)
        elif isinstance(value, str) and value.strip():
            row[field] = value.strip()
        else:
            raise ValueError(f"{field} must be a non-empty text value, got {value!r}")
    if row["ArrivalDateMonth"] not in MONTH_ORDER:
        raise ValueError(f"ArrivalDateMonth must be a full month name, got {row['ArrivalDateMonth']!r}")
    frame = pd.DataFrame([row])
    frame[TEXT_FIELDS] = frame[TEXT_FIELDS].astype(object)
    return frame


def to_model_input(booking: dict) -> pd.DataFrame:
    """Validated raw fields + the engineered features, in the model's column order."""
    try:
        engineered = add_engineered_features(validate_booking(booking))
    except (ValueError, TypeError) as err:
        raise ValueError(f"Invalid booking: {err}") from err
    return engineered[FEATURES]


@lru_cache(maxsize=4)
def load_deployed(art_dir: str) -> tuple:
    """Load the saved pipeline and its metadata once. Never trains anything."""
    art = Path(art_dir)
    if not (art / ARTIFACT_NAME).exists():
        raise FileNotFoundError(f"{art / ARTIFACT_NAME} not found. Create it once with: "
                                "python -m src.classification.predict --build")
    meta = json.loads((art / META_NAME).read_text())
    for lib, version in (("scikit-learn", sklearn.__version__), ("xgboost", xgboost.__version__)):
        if meta["versions"].get(lib) != version:
            warnings.warn(f"{lib} {version} installed, artifact was saved with {meta['versions'].get(lib)}")
    return joblib.load(art / ARTIFACT_NAME), meta


def predict_cancellation(booking: dict, art_dir: Path | None = None) -> dict:
    """Probability that the booking will be canceled, and the 0/1 label at the frozen threshold."""
    if art_dir is None:
        art_dir = output_dirs(load_config(CONFIG_PATH))[1]
    pipe, meta = load_deployed(str(art_dir))
    probability = float(pipe.predict_proba(to_model_input(booking))[0, 1])
    return {"probability": probability, "label": int(probability >= meta["threshold"]),
            "model": meta["model"], "threshold": meta["threshold"]}


def selected_test_scores(final_dir: Path, model: str) -> dict:
    """The selected model's one-time test scores, if final.py has run."""
    path = final_dir / "test_results.csv"
    if not path.exists():
        return {}
    row = pd.read_csv(path).set_index("model").loc[model]
    return {c: float(row[c]) for c in row.index if c.startswith("test_")}


def build_final_artifact(cfg: dict) -> dict:
    """Rebuild the FROZEN model on train (same as final.py tested) and save pipeline + metadata."""
    out_dir, art_dir = output_dirs(cfg)
    selection = read_selection(out_dir / "final")
    train, _, _ = load_classification_frames(cfg)
    X_tr, y_tr = select_features(train, TASK)
    pipe = rebuild_tuned_pipeline(selection["model"], cfg["project"]["random_seed"],
                                  out_dir / "tuning", X_tr, y_tr)
    meta = {
        "model": selection["model"],
        "best_params": selection["best_params"],
        "threshold": selection["threshold"],
        "selection_frozen_at": selection.get("frozen_at"),
        "val_f1": selection["val_f1"],
        "test_scores": selected_test_scores(out_dir / "final", selection["model"]),
        "trained_on": f"train split only ({len(X_tr)} rows)",
        "features": FEATURES,
        "required_input_fields": REQUIRED_FIELDS,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "pandas": pd.__version__},
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    art_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, art_dir / ARTIFACT_NAME)
    for folder in (art_dir, out_dir / "final"):
        (folder / META_NAME).write_text(json.dumps(meta, indent=2))
    load_deployed.cache_clear()
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="IsCanceled prediction with the deployed model")
    parser.add_argument("--build", action="store_true",
                        help="create the deployed artifact from the frozen selection (run once)")
    parser.add_argument("--booking", type=Path, help="JSON file with one booking (default: example)")
    args = parser.parse_args()

    if args.build:
        meta = build_final_artifact(load_config(CONFIG_PATH))
        print(f"Saved {meta['model']} ({meta['trained_on']}) -> artifacts/classification/{ARTIFACT_NAME}")
        return
    booking = json.loads(args.booking.read_text()) if args.booking else EXAMPLE_BOOKING
    result = predict_cancellation(booking)
    print(json.dumps(booking, indent=2))
    print(f"\nP(canceled) = {result['probability']:.3f} -> label {result['label']} "
          f"({'canceled' if result['label'] else 'kept'}) | model {result['model']}, "
          f"threshold {result['threshold']}")


if __name__ == "__main__":
    main()