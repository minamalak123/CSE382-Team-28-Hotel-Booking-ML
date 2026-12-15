import json

import pandas as pd
import pytest

import src.classification.final as final
import src.classification.select as sel
from src.classification.evaluate import METRICS
from src.data.split import make_split
from src.features.feature_lists import add_engineered_features, select_features
from tests.fakes import fake_raw_bookings

CFG = {"project": {"random_seed": 42},
       "validation": {"test_size": 0.20, "validation_size": 0.20, "cross_validation_folds": 5}}
NAMES = ["logistic_regression", "decision_tree"]
BEST = {"logistic_regression": {"model__C": 0.1, "model__class_weight": "balanced"},
        "decision_tree": {"model__max_depth": 4, "model__min_samples_leaf": 5}}


@pytest.fixture
def setup(tmp_path):
    """Fake split + best.json files + frozen selection, like the real pipeline makes."""
    raw = fake_raw_bookings(400, seed=0)
    labels = make_split(raw, CFG)
    df = add_engineered_features(raw)
    train, test = df[labels == "train"], df[labels == "test"]
    out = tmp_path / "out"
    (out / "tuning").mkdir(parents=True)
    (out / "final").mkdir(parents=True)
    for name in NAMES:
        (out / "tuning" / f"{name}_best.json").write_text(json.dumps({"best_params": BEST[name]}))
    selection = {"model": "decision_tree", "config": "tuned", "best_params": BEST["decision_tree"],
                 "cv_f1_mean": 0.8, "val_f1": 0.8, "threshold": 0.5}
    (out / "final" / "selection_frozen.json").write_text(json.dumps(selection))
    return train, test, out


def test_tuned_models_are_those_with_best_json(setup):
    _, _, out = setup
    assert final.tuned_models(out / "tuning") == NAMES


def test_rebuilt_pipeline_uses_the_saved_best_params(setup):
    train, _, out = setup
    X_tr, y_tr = select_features(train, "classification")
    pipe = final.rebuild_tuned_pipeline("decision_tree", 42, out / "tuning", X_tr, y_tr)
    params = pipe.get_params()
    assert all(params[k] == v for k, v in BEST["decision_tree"].items())


def test_refuses_without_frozen_selection(setup):
    train, test, out = setup
    (out / "final" / "selection_frozen.json").unlink()
    with pytest.raises(FileNotFoundError, match="select"):
        final.run_final(NAMES, 42, train, test, out)


def test_refuses_when_selected_model_has_no_tuned_results(setup):
    train, test, out = setup
    with pytest.raises(ValueError, match="no tuned results"):
        final.run_final(["logistic_regression"], 42, train, test, out)


def test_scores_every_model_once_and_writes_outputs(setup):
    train, test, out = setup
    res = final.run_final(NAMES, 42, train, test, out)
    assert list(res["model"]) == NAMES
    assert res["selected"].tolist() == [False, True]
    metric_cols = [f"test_{m}" for m in METRICS]
    assert ((res[metric_cols] >= 0) & (res[metric_cols] <= 1)).all().all()
    for f in ("test_results.csv", "roc_curves_test.png", "pr_curves_test.png",
              "logistic_regression_cm_test.png", "decision_tree_cm_test.png", "test_runs_log.csv"):
        assert (out / "final" / f).exists(), f


def test_second_run_refused_and_force_is_logged(setup):
    train, test, out = setup
    final.run_final(NAMES, 42, train, test, out)
    with pytest.raises(RuntimeError, match="already used"):
        final.run_final(NAMES, 42, train, test, out)
    final.run_final(NAMES, 42, train, test, out, force=True)
    log = pd.read_csv(out / "final" / "test_runs_log.csv")
    assert log["forced"].tolist() == [False, True]


def test_main_refuses_before_loading_any_data(setup, monkeypatch):
    _, _, out = setup
    (out / "final" / "selection_frozen.json").unlink()

    def must_not_load(cfg):
        raise AssertionError("test data was loaded before the checks")

    monkeypatch.setattr(final, "load_config", lambda path: CFG)
    monkeypatch.setattr(final, "output_dirs", lambda cfg: (out, out / "art"))
    monkeypatch.setattr(final, "load_classification_frames", must_not_load)
    monkeypatch.setattr("sys.argv", ["prog"])
    with pytest.raises(FileNotFoundError, match="select"):
        final.main()


def test_selection_cannot_change_after_the_test_run(setup):
    train, test, out = setup
    final.run_final(NAMES, 42, train, test, out)
    with pytest.raises(RuntimeError, match="frozen"):
        sel.select(out, NAMES)