"""Tests for src/inference: booking validation, per-task inputs, segment names, and the
three predictions when their saved artifacts exist (skipped otherwise)."""
import pandas as pd
import pytest

from src.classification.predict import REQUIRED_FIELDS
from src.features.feature_lists import get_feature_lists
from src.inference import clustering as clu
from src.inference import regression as reg
from src.inference.booking import EXAMPLES, engineered_frame, task_input, with_adr

BOOKING = EXAMPLES["Direct guest, two weeks out"]


def test_examples_have_exactly_the_required_fields():
    for b in EXAMPLES.values():
        assert set(b) == set(REQUIRED_FIELDS)


@pytest.mark.parametrize("task", ["regression", "classification", "clustering"])
def test_task_input_has_the_task_columns_in_order(task):
    fl = get_feature_lists(task)
    X = task_input(with_adr(BOOKING, 100.0), task)
    assert list(X.columns) == fl["numeric"] + fl["categorical"]
    assert len(X) == 1


def test_regression_input_never_contains_the_target():
    X = task_input(with_adr(BOOKING, None), "regression")
    assert "ADR" not in X.columns


def test_engineered_columns_are_computed():
    row = engineered_frame(BOOKING).iloc[0]
    assert row["TotalNights"] == BOOKING["StaysInWeekendNights"] + BOOKING["StaysInWeekNights"]
    assert row["TotalGuests"] == 2 and row["HasAgent"] == 0 and row["HasCompany"] == 0


def test_impossible_date_gets_a_readable_error():
    bad = dict(BOOKING, ArrivalDateMonth="February", ArrivalDateDayOfMonth=30)
    with pytest.raises(ValueError, match="February 2017 has no day 30"):
        engineered_frame(bad)


def test_leak_columns_are_refused():
    with pytest.raises(ValueError, match="not allowed"):
        engineered_frame(dict(BOOKING, AssignedRoomType="A"))


def test_booking_without_guests_is_refused():
    with pytest.raises(ValueError, match="at least 1 guest"):
        engineered_frame(dict(BOOKING, Adults=0, Children=0, Babies=0))


def test_segment_name_reads_the_profile():
    far_group = pd.Series({"top_MarketSegment": "Groups", "top_CustomerType": "Transient",
                           "median_LeadTime": 210, "median_ADR": 75, "median_TotalGuests": 2,
                           "median_TotalOfSpecialRequests": 0})
    assert clu.segment_name(far_group) == "Group bookers · book far ahead, low rate"
    solo = far_group.copy()
    solo.update({"top_MarketSegment": "Corporate", "median_LeadTime": 7, "median_ADR": 100,
                 "median_TotalGuests": 1})
    assert clu.segment_name(solo) == "Corporate guests · last-minute, solo"


@pytest.mark.skipif(not reg.ARTIFACT.exists(), reason="regression artifact not built")
def test_predict_adr_is_a_plausible_rate():
    out = reg.predict_adr(BOOKING)
    assert 20 < out["adr"] < 400 and out["model"]


@pytest.mark.skipif(not clu.available(), reason="no tuned GMM / K-Means artifact")
def test_assign_segment_returns_a_known_cluster():
    out = clu.assign_segment(BOOKING)
    assert out["cluster"] in clu.profiles(out["algorithm"]).index
    assert out["name"]
    if out["probability"] is not None:
        assert 0 <= out["probability"] <= 1


def test_unknown_regression_variant_is_refused():
    with pytest.raises(ValueError, match="unknown regression variant"):
        reg.frozen_selection("best_guess")


@pytest.mark.skipif(not reg.has_variant("gap_limited"), reason="no gap-limited freeze")
def test_gap_limited_freeze_respects_its_limit():
    sel = reg.frozen_selection("gap_limited")
    assert sel["r2_gap_percentage_points"] <= sel["max_gap_points"]


@pytest.mark.skipif("gap_limited" not in reg.available(), reason="gap-limited artifact not built")
def test_gap_limited_prediction_is_a_plausible_rate():
    out = reg.predict_adr(BOOKING, "gap_limited")
    assert 20 < out["adr"] < 400 and out["variant"] == "gap_limited"
