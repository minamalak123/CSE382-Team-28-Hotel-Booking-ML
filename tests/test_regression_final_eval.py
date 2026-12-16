import pytest

from src.features.feature_lists import select_features
from src.regression import final_eval
from tests.test_preprocess import fake_bookings

SUMMARY = {"ridge": {"best_params": {"model__alpha": 10.0}},
           "decision_tree": {"best_params": {"model__max_depth": 3}}}


@pytest.fixture(scope="module")
def frames():
    X, y = select_features(fake_bookings(400), "regression")
    return X.iloc[:300], y.iloc[:300], X.iloc[300:], y.iloc[300:]


def test_refuses_without_freeze_file(tmp_path, monkeypatch):
    monkeypatch.setattr(final_eval, "FREEZE_FILE", tmp_path / "selection_frozen.json")
    monkeypatch.setattr(final_eval, "load_test_frame", lambda cfg: pytest.fail("test data loaded"))
    with pytest.raises(SystemExit, match="freeze"):
        final_eval.main([])


def test_refuses_to_score_twice(tmp_path, monkeypatch):
    frozen = tmp_path / "selection_frozen.json"
    results = tmp_path / "test_results.csv"
    frozen.write_text("{}")
    results.write_text("done")
    monkeypatch.setattr(final_eval, "FREEZE_FILE", frozen)
    monkeypatch.setattr(final_eval, "RESULTS_FILE", results)
    monkeypatch.setattr(final_eval, "load_test_frame", lambda cfg: pytest.fail("test data loaded"))
    with pytest.raises(SystemExit, match="once"):
        final_eval.main([])
    assert results.read_text() == "done"


def test_scores_every_model_and_marks_the_selected_one(frames):
    table, model = final_eval.evaluate_test(*frames, SUMMARY, "ridge", seed=42)
    assert len(table) == 6
    assert table.loc[table["selected"], ["kind", "model"]].values.tolist() == [["tuned", "ridge"]]
    assert table["test_all_RMSE"].notna().all()
    assert model["model"].alpha == 10.0


def test_unknown_selected_model_fails(frames):
    with pytest.raises(ValueError, match="no tuning result"):
        final_eval.evaluate_test(*frames, SUMMARY, "xgboost_v2", seed=42)