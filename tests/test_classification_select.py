import inspect
import json

import pandas as pd
import pytest

import src.classification.select as sel

NAMES = ["logistic_regression", "xgboost", "random_forest", "knn"]


def write_tuned(out_dir, name, val_f1, cv_f1, fit_seconds=1.0):
    """Minimal tuned results row + best.json for one model."""
    tuning = out_dir / "tuning"
    tuning.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"model": name, "config": "tuned", "feature_set": "default",
                   "cv_f1_mean": cv_f1, "cv_f1_sd": 0.01, "val_f1": val_f1,
                   "fit_seconds": fit_seconds}]).to_csv(tuning / f"{name}_results.csv", index=False)
    (tuning / f"{name}_best.json").write_text(json.dumps({"best_params": {"model__x": name}}))


@pytest.fixture
def four_models(tmp_path):
    for name, val_f1, cv_f1 in [("logistic_regression", 0.755, 0.771), ("xgboost", 0.822, 0.812),
                                ("random_forest", 0.815, 0.809), ("knn", 0.780, 0.775)]:
        write_tuned(tmp_path, name, val_f1, cv_f1)
    return tmp_path


def test_highest_val_f1_wins_and_json_has_agreed_keys(four_models):
    selection = sel.select(four_models, NAMES)
    assert selection["model"] == "xgboost"
    assert selection["best_params"] == {"model__x": "xgboost"}
    saved = json.loads((four_models / "final" / "selection_frozen.json").read_text())
    for key in ("model", "config", "best_params", "cv_f1_mean", "val_f1", "threshold"):
        assert key in saved
    assert saved["config"] == "tuned" and saved["threshold"] == 0.5


def test_tie_on_val_f1_goes_to_higher_cv_f1(tmp_path):
    write_tuned(tmp_path, "logistic_regression", 0.80, 0.79)
    write_tuned(tmp_path, "xgboost", 0.80, 0.81)
    assert sel.select(tmp_path, ["logistic_regression", "xgboost"])["model"] == "xgboost"


def test_full_tie_goes_to_faster_model(tmp_path):
    write_tuned(tmp_path, "logistic_regression", 0.80, 0.80, fit_seconds=1.0)
    write_tuned(tmp_path, "xgboost", 0.80, 0.80, fit_seconds=5.0)
    assert sel.select(tmp_path, ["logistic_regression", "xgboost"])["model"] == "logistic_regression"


def test_missing_model_blocks_the_real_run(tmp_path):
    write_tuned(tmp_path, "xgboost", 0.82, 0.81)
    with pytest.raises(FileNotFoundError, match="knn"):
        sel.select(tmp_path, NAMES)


def test_preview_ranks_partial_results_and_writes_nothing(tmp_path):
    write_tuned(tmp_path, "xgboost", 0.82, 0.81)
    assert sel.select(tmp_path, NAMES, preview=True)["model"] == "xgboost"
    assert not (tmp_path / "final").exists()


def test_refuses_after_the_test_set_was_used(four_models):
    (four_models / "final").mkdir()
    (four_models / "final" / "test_results.csv").write_text("model\nxgboost\n")
    with pytest.raises(RuntimeError, match="frozen"):
        sel.select(four_models, NAMES)


def test_only_the_named_models_can_be_selected(four_models):
    chosen = ["logistic_regression", "random_forest", "knn"]
    selection = sel.select(four_models, chosen)
    assert selection["model"] == "random_forest"
    assert {c["model"] for c in selection["candidates"]} == set(chosen)
    saved = json.loads((four_models / "final" / "selection_frozen.json").read_text())
    assert saved["models_compared"] == chosen


def test_select_never_loads_data():
    source = inspect.getsource(sel)
    assert "load_classification_frames" not in source and "load_split" not in source