import json

import joblib
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from src.features.feature_lists import select_features
from src.regression import final_eval
from src.regression.compare import FROZEN_SETUP, RECORD_KEYS
from src.regression.models import BUILDERS
from src.regression.tune import fold_fingerprint
from tests.test_preprocess import fake_bookings

PARAMS = {"ridge": {"model__alpha": 10.0}, "decision_tree": {"model__max_depth": 3},
          "random_forest": {"model__n_estimators": 10},
          "xgboost": {"model__n_estimators": 20, "model__max_depth": 3},
          "mlp": {"model__hidden_layer_sizes": [8], "model__max_iter": 50}}
GAP_PARAMS = {"ridge": {"model__alpha": 0.5}, "decision_tree": {"model__max_depth": 2},   # differ
              "random_forest": {"model__n_estimators": 5},                                # from PARAMS
              "xgboost": {"model__n_estimators": 10, "model__max_depth": 2},
              "mlp": None}                                       # mlp: no eligible gap-limited candidate
HISTORICAL = {"selected_model": "xgboost_v2", "best_params": {"model__max_depth": 4},
              "setup": {"zero_adr_in_training": False, "year_in_features": True},
              "fold_fingerprint": "c68432c973877d61"}


def _folds(train, cfg):
    return list(KFold(5, shuffle=True, random_state=0).split(train))


@pytest.fixture(scope="module")
def frames():
    df = fake_bookings(400)
    return df.iloc[:200], df.iloc[200:300], df.iloc[300:]


@pytest.fixture(scope="module")
def fp(frames):
    train = frames[0]
    return fold_fingerprint(select_features(train, "regression")[0].index, _folds(train, None))


def _summary(fp):
    return {n: {**dict.fromkeys(RECORD_KEYS), "best_params": p, "fold_fingerprint": fp,
                "best_constrained": GAP_PARAMS[n] and {"best_params": GAP_PARAMS[n],
                                                       "r2_gap_percentage_points": 3.0}}
            for n, p in PARAMS.items()}


def _frozen(fp, **change):
    return {"selected_model": "ridge", "best_params": PARAMS["ridge"], "setup": FROZEN_SETUP,
            "fold_fingerprint": fp, **change}


def _gap_frozen(fp, **change):
    return _frozen(fp, **{"best_params": GAP_PARAMS["ridge"], "max_gap_points": 5.0, **change})


@pytest.fixture
def mocked(frames, fp, tmp_path, monkeypatch):
    """main() on synthetic data: the test loader records whether it was called."""
    train, val, test = frames
    calls = []
    monkeypatch.setattr(final_eval, "load_config", lambda path: {"project": {"random_seed": 42}})
    monkeypatch.setattr(final_eval, "load_regression_frames", lambda cfg: (train, val))
    monkeypatch.setattr(final_eval, "cv_folds", _folds)
    monkeypatch.setattr(final_eval, "load_summary", lambda: _summary(fp))
    monkeypatch.setattr(final_eval, "load_test_frame", lambda cfg: calls.append(1) or test)
    for name, file in (("FREEZE_FILE", "selection_frozen.json"), ("RESULTS_FILE", "test_results.csv"),
                       ("MODEL_FILE", "final_model.joblib"),
                       ("GAP_FREEZE_FILE", "selection_gap_frozen.json"),
                       ("GAP_RESULTS_FILE", "test_results_gap_limited.csv"),
                       ("GAP_MODEL_FILE", "final_model_gap_limited.joblib")):
        monkeypatch.setattr(final_eval, name, tmp_path / file)
    return tmp_path, calls


def test_refuses_without_freeze_file(mocked):
    _, calls = mocked
    with pytest.raises(SystemExit, match="freeze"):
        final_eval.main([])
    assert not calls


def test_refuses_to_score_twice(mocked):
    root, calls = mocked
    (root / "selection_frozen.json").write_text("{}")
    (root / "test_results.csv").write_text("done")
    with pytest.raises(SystemExit, match="once"):
        final_eval.main([])
    assert (root / "test_results.csv").read_text() == "done" and not calls


@pytest.mark.parametrize("frozen, message", [
    (HISTORICAL, "not one of the current models"),
    ({"selected_model": "ridge"}, "incompatible freeze file"),
    ("setup", "feature setup"), ("fold", "folds changed"), ("params", "re-tuned")])
def test_incompatible_freeze_is_rejected_before_test_data_and_left_unchanged(
        mocked, fp, frozen, message):
    root, calls = mocked
    if isinstance(frozen, str):                               # a changed copy of a valid freeze
        frozen = {"setup": _frozen(fp, setup={"feature_set": "strict", "year_in_features": True}),
                  "fold": _frozen(fp, fold_fingerprint="other"),
                  "params": _frozen(fp, best_params={"model__alpha": 1.0})}[frozen]
    path = root / "selection_frozen.json"
    path.write_text(json.dumps(frozen))
    before = path.read_bytes()
    with pytest.raises(SystemExit, match=message):
        final_eval.main([])
    assert not calls and path.read_bytes() == before
    assert not (root / "test_results.csv").exists()


def test_valid_freeze_scores_the_test_set_once(mocked, fp):
    root, calls = mocked
    (root / "selection_frozen.json").write_text(json.dumps(_frozen(fp)))
    final_eval.main([])
    table = pd.read_csv(root / "test_results.csv")
    assert calls == [1] and (root / "final_model.joblib").exists()
    assert len(table) == 12
    assert table["kind"].value_counts().to_dict() == {"reference": 2, "default": 5,
                                                      "tuned_unrestricted": 5}
    assert table.loc[table["selected"], ["kind", "model"]].values.tolist() == [
        ["tuned_unrestricted", "ridge"]]
    assert {"test_MAE", "test_MSE", "test_RMSE", "test_R2"} <= set(table.columns)
    assert not [c for c in table.columns if "zero" in c or "positive" in c or "_all_" in c]


def test_selected_model_uses_the_frozen_params(frames):
    train, val, test = frames
    X, y = select_features(pd.concat([train, val]), "regression")
    X_test, y_test = select_features(test, "regression")
    summary = {n: {"best_params": PARAMS[n]} for n in ("ridge", "decision_tree")}
    table, model = final_eval.evaluate_test(X, y, X_test, y_test, summary, "ridge", seed=42)
    assert len(table) == 6 and model["model"].alpha == 10.0


def _originals(root, fp):
    """The verified main-mode files; the gap-limited mode must leave them byte-identical."""
    files = {"selection_frozen.json": json.dumps(_frozen(fp)), "test_results.csv": "original",
             "final_model.joblib": "original model"}
    for f, text in files.items():
        (root / f).write_text(text)
    return {f: (root / f).read_bytes() for f in files}


def test_gap_mode_scores_best_constrained_in_separate_files(mocked, fp):
    root, calls = mocked
    before = _originals(root, fp)
    (root / "selection_gap_frozen.json").write_text(json.dumps(_gap_frozen(fp)))
    final_eval.main(["--gap-limited"])
    table = pd.read_csv(root / "test_results_gap_limited.csv").set_index("model")
    assert calls == [1] and len(table) == 5 and set(table["kind"]) == {"tuned_gap_limited"}
    assert table.index[table["selected"]].tolist() == ["ridge"]
    assert "no eligible" in table.loc["mlp", "note"] and pd.isna(table.loc["mlp", "test_RMSE"])
    assert table.drop(index="mlp")["test_RMSE"].notna().all()
    model = joblib.load(root / "final_model_gap_limited.joblib")
    assert model["model"].alpha == 0.5                     # best_constrained, not the unrestricted 10.0
    assert "prep" in model.named_steps                     # full preprocessing + model pipeline
    assert {f: (root / f).read_bytes() for f in before} == before


@pytest.mark.parametrize("change, message", [
    ({"best_params": PARAMS["ridge"]}, "re-tuned"),        # unrestricted params in a gap freeze
    ({"max_gap_points": 10.0}, "limit"),
    ({"selected_model": "mlp", "best_params": None}, "no gap-limited"),
    ({"fold_fingerprint": "other"}, "folds changed"),
    ({"setup": {"feature_set": "strict", "year_in_features": True}}, "feature setup")])
def test_invalid_gap_freeze_is_rejected_before_test_data(mocked, fp, change, message):
    root, calls = mocked
    before = _originals(root, fp)
    path = root / "selection_gap_frozen.json"
    path.write_text(json.dumps(_gap_frozen(fp, **change)))
    frozen = path.read_bytes()
    with pytest.raises(SystemExit, match=message):
        final_eval.main(["--gap-limited"])
    assert not calls and path.read_bytes() == frozen
    assert not (root / "test_results_gap_limited.csv").exists()
    assert not (root / "final_model_gap_limited.joblib").exists()
    assert {f: (root / f).read_bytes() for f in before} == before


def test_gap_freeze_rejected_when_saved_candidate_breaks_the_limit(mocked, fp, monkeypatch):
    root, calls = mocked
    summary = _summary(fp)
    summary["ridge"]["best_constrained"]["r2_gap_percentage_points"] = 6.0
    monkeypatch.setattr(final_eval, "load_summary", lambda: summary)
    (root / "selection_gap_frozen.json").write_text(json.dumps(_gap_frozen(fp)))
    with pytest.raises(SystemExit, match="limit"):
        final_eval.main(["--gap-limited"])
    assert not calls


def test_gap_mode_refuses_to_score_twice_and_needs_its_own_freeze(mocked, fp):
    root, calls = mocked
    _originals(root, fp)
    with pytest.raises(SystemExit, match="freeze-gap"):    # main freeze alone is not enough
        final_eval.main(["--gap-limited"])
    (root / "selection_gap_frozen.json").write_text(json.dumps(_gap_frozen(fp)))
    (root / "test_results_gap_limited.csv").write_text("done")
    with pytest.raises(SystemExit, match="once"):
        final_eval.main(["--gap-limited"])
    assert not calls and (root / "test_results_gap_limited.csv").read_text() == "done"


def test_unknown_selected_model_fails(frames):
    with pytest.raises(ValueError, match="no tuning result"):
        final_eval.evaluate_test(None, None, None, None, {"ridge": {}}, "xgboost_v2", seed=42)


def test_current_models_only():
    assert set(PARAMS) == set(BUILDERS)
    text = open("src/regression/final_eval.py", encoding="utf-8").read()
    assert "xgboost_v2" not in text and "subgroup" not in text and "_flat" not in text
