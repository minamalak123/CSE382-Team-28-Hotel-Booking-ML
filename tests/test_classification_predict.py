import json
from pathlib import Path

import joblib
import numpy as np
import pytest
import sklearn
import xgboost
from sklearn.pipeline import Pipeline

import src.classification.predict as pred
from src.classification.models import get_model
from src.features.feature_lists import add_engineered_features, select_features
from tests.fakes import fake_raw_bookings

REAL_ARTIFACT = Path("artifacts/classification") / pred.ARTIFACT_NAME
RAW = Path("data/raw/H2.csv")


def to_booking(row) -> dict:
    """One data row -> the 24 raw input fields, as plain Python values (NaN -> None)."""
    booking = {}
    for field in pred.REQUIRED_FIELDS:
        value = row[field]
        if isinstance(value, float) and np.isnan(value):
            value = None
        booking[field] = value.item() if hasattr(value, "item") else value
    return booking


@pytest.fixture
def deployed(tmp_path):
    """A small fitted pipeline saved like build_final_artifact does, plus fake bookings."""
    raw = fake_raw_bookings(300, seed=0)
    raw.loc[raw.index[::7], "Agent"] = None
    df = add_engineered_features(raw)
    X, y = select_features(df, "classification")
    pipe = get_model("logistic_regression").build(42).fit(X, y)
    art = tmp_path / "art"
    art.mkdir()
    joblib.dump(pipe, art / pred.ARTIFACT_NAME)
    meta = {"model": "logistic_regression", "threshold": 0.5,
            "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__}}
    (art / pred.META_NAME).write_text(json.dumps(meta))
    return art, pipe, df


def test_save_load_gives_the_same_probabilities(deployed):
    art, pipe, df = deployed
    rows = df.head(20)
    direct = pipe.predict_proba(select_features(rows, "classification")[0])[:, 1]
    via_api = [pred.predict_cancellation(to_booking(r), art_dir=art)["probability"]
               for _, r in rows.iterrows()]
    assert np.allclose(direct, via_api, atol=1e-12)


def test_output_follows_the_agreed_contract(deployed):
    art, _, df = deployed
    out = pred.predict_cancellation(to_booking(df.iloc[0]), art_dir=art)
    assert set(out) == {"probability", "label", "model", "threshold"}
    assert 0.0 <= out["probability"] <= 1.0
    assert out["label"] in (0, 1)
    assert out["label"] == int(out["probability"] >= out["threshold"])


def test_missing_field_raises_a_clear_error(deployed):
    art, _, df = deployed
    booking = to_booking(df.iloc[0])
    del booking["LeadTime"]
    with pytest.raises(ValueError, match="Missing fields \\['LeadTime'\\]"):
        pred.predict_cancellation(booking, art_dir=art)


@pytest.mark.parametrize("field, value", [("ReservationStatus", "Canceled"), ("IsCanceled", 1),
                                          ("BookingChanges", 2), ("AssignedRoomType", "A")])
def test_leaky_fields_are_refused(deployed, field, value):
    art, _, df = deployed
    with pytest.raises(ValueError, match="not allowed"):
        pred.predict_cancellation({**to_booking(df.iloc[0]), field: value}, art_dir=art)


@pytest.mark.parametrize("change, reason", [({"Adults": 0, "Children": 0, "Babies": 0}, "1 guest"),
                                            ({"ADR": 5000.0}, "ADR must be")])
def test_impossible_bookings_are_refused_like_in_training(deployed, change, reason):
    art, _, df = deployed
    with pytest.raises(ValueError, match=reason):
        pred.predict_cancellation({**to_booking(df.iloc[0]), **change}, art_dir=art)


@pytest.mark.parametrize("field, value", [("LeadTime", "120"), ("Adults", True), ("ADR", -1),
                                          ("ArrivalDateMonth", "Aug"), ("Meal", "")])
def test_wrong_values_are_refused(deployed, field, value):
    art, _, df = deployed
    with pytest.raises(ValueError):
        pred.predict_cancellation({**to_booking(df.iloc[0]), field: value}, art_dir=art)


def test_unseen_category_warns_but_still_predicts(deployed):
    art, _, df = deployed
    with pytest.warns(UserWarning, match="not seen in training"):
        out = pred.predict_cancellation({**to_booking(df.iloc[0]), "Country": "XYZ"}, art_dir=art)
    assert 0.0 <= out["probability"] <= 1.0


def test_empty_agent_is_treated_as_missing_like_in_training(deployed):
    art, pipe, df = deployed
    row = df.iloc[[0]].copy()
    row["Agent"] = np.nan
    row["HasAgent"] = 0
    direct = pipe.predict_proba(select_features(row, "classification")[0])[0, 1]
    via_api = pred.predict_cancellation({**to_booking(df.iloc[0]), "Agent": None}, art_dir=art)
    assert via_api["probability"] == pytest.approx(direct, abs=1e-12)


def test_prediction_never_trains(deployed, monkeypatch):
    art, _, df = deployed

    def no_training(*args, **kwargs):
        raise AssertionError("predict_cancellation tried to train a model")

    monkeypatch.setattr(Pipeline, "fit", no_training)
    out = pred.predict_cancellation(to_booking(df.iloc[0]), art_dir=art)
    assert out["model"] == "logistic_regression"


def test_missing_artifact_points_to_the_build_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="--build"):
        pred.predict_cancellation(pred.EXAMPLE_BOOKING, art_dir=tmp_path)


def test_real_artifact_matches_the_saved_pipeline_on_val_rows():
    if not REAL_ARTIFACT.exists() or not RAW.exists():
        pytest.skip("needs data/raw/H2.csv and the built artifact (python -m src.classification.predict --build)")
    from src.classification.data import load_classification_frames
    from src.data.eda import load_config
    _, val, _ = load_classification_frames(load_config())
    strict = [f for f in pred.REQUIRED_FIELDS if f not in pred.NULLABLE_FIELDS]
    rows = val[val[strict].notna().all(axis=1)].head(50)
    pipe = joblib.load(REAL_ARTIFACT)
    direct = pipe.predict_proba(select_features(rows, "classification")[0])[:, 1]
    via_api = [pred.predict_cancellation(to_booking(r))["probability"] for _, r in rows.iterrows()]
    assert np.allclose(direct, via_api, atol=1e-12)