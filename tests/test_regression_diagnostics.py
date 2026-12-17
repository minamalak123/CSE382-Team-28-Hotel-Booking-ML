import numpy as np
import pandas as pd
import pytest

from src.data.split import make_groups
from src.features.feature_lists import select_features
from src.regression.diagnostics import adr_gaps, feature_overlap, matched_mask
from tests.test_preprocess import fake_bookings

BASE = fake_bookings(20)       

def frame(rows, ids=None):
    df = BASE.iloc[[v for v, _ in rows]].copy()
    df["ADR"] = [float(a) for _, a in rows]
    df.index = ids if ids is not None else range(len(rows))
    return df


def test_base_vectors_are_all_different():
    assert make_groups(select_features(BASE, "regression")[0]).nunique() == 20


def test_traced_example():
    train = frame([(0, 100), (0, 110), (1, 80)])
    val = frame([(0, 104), (3, 90)], ids=[100, 101])
    summary, gaps = feature_overlap(train, val)
    assert summary.iloc[0].to_dict() == pytest.approx(
        {"val_rows": 2, "matched_rows": 1, "matched_pct": 50.0, "matched_vectors": 1})
    assert adr_gaps(train, val).to_dict() == pytest.approx({100: 1.0})    
    assert gaps.loc[0, "share_below_1"] == 0 and gaps.loc[0, "share_below_5"] == 1


def test_no_match_gives_zero_and_blank_gap_stats():
    summary, gaps = feature_overlap(frame([(0, 100)]), frame([(5, 100)], ids=[100]))
    assert summary.loc[0, "matched_rows"] == 0 and summary.loc[0, "matched_pct"] == 0
    assert gaps.iloc[0].isna().all()


def test_missing_values_match_each_other():
    assert pd.isna(BASE.loc[12, "Agent"])                     
    gaps = adr_gaps(frame([(12, 100)]), frame([(12, 101)], ids=[100]))
    assert gaps.to_dict() == pytest.approx({100: 1.0})


def test_adr_is_not_part_of_the_match():
    gaps = adr_gaps(frame([(2, 50)]), frame([(2, 300)], ids=[100]))
    assert gaps.to_dict() == pytest.approx({100: 250.0})


def test_mask_follows_validation_row_ids_and_order():
    train = frame([(0, 100)])
    val = frame([(5, 90), (0, 95), (7, 80)], ids=[9001, 37, 512])
    mask = matched_mask(train, val)
    assert mask.index.equals(val.index)
    assert mask.tolist() == [False, True, False]


def test_matching_works_without_adr_in_either_frame():
    train = frame([(0, 100), (4, 50)])
    val = frame([(5, 90), (0, 95), (4, 80), (7, 80)], ids=[9001, 37, 512, 8])
    with_adr = matched_mask(train, val)
    without = matched_mask(train.drop(columns="ADR"), val.drop(columns="ADR"))
    assert without.equals(with_adr) and without.tolist() == [False, True, True, False]


def test_columns_that_are_not_model_inputs_are_ignored():
    train, val = frame([(0, 100)]), frame([(0, 100)], ids=[100])
    train["Note"], val["Note"] = "a", "b"                      # not a model input
    assert matched_mask(train, val).tolist() == [True]


def test_ids_are_joint_not_per_frame():
    assert not matched_mask(frame([(1, 100)]), frame([(3, 100)], ids=[100])).any()


def test_several_train_matches_use_their_mean():
    train = frame([(0, 100), (0, 110), (0, 150)])            
    val = frame([(0, 120), (0, 130)], ids=[100, 101])
    assert adr_gaps(train, val).to_dict() == pytest.approx({100: 0.0, 101: 10.0})
    summary, gaps = feature_overlap(train, val)
    assert summary.loc[0, "matched_vectors"] == 1
    assert gaps.loc[0, "mean"] == pytest.approx(5.0) and gaps.loc[0, "max"] == pytest.approx(10.0)


def test_validation_adr_never_enters_the_train_mean():
    train = frame([(0, 100), (0, 110), (0, 150)])
    gaps = adr_gaps(train, frame([(0, 900)], ids=[100]))
    assert gaps.to_dict() == pytest.approx({100: 780.0})     