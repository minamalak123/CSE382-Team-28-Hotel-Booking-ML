import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline

import src.classification.baseline as baseline
import src.classification.models as registry
import src.classification.tune as tune
from src.classification.data import check_split_integrity
from src.classification.evaluate import (METRICS, classification_metrics, fold_summary,
                                         save_confusion_matrix)
from src.data.split import SPLIT_FILE, make_split
from src.features.feature_lists import add_engineered_features
from tests.fakes import fake_raw_bookings

CFG = {"project": {"random_seed": 42},
       "validation": {"test_size": 0.20, "validation_size": 0.20, "cross_validation_folds": 5}}
RAW = Path("data/raw/H2.csv")
EXPECTED_COLUMNS = (["model", "config", "feature_set"]
                    + [f"cv_{m}_{s}" for m in METRICS for s in ("mean", "sd")]
                    + [f"val_{m}" for m in METRICS] + ["fit_seconds"])


class LockedTestSplit:
    """Stand-in for the test split: any use at all raises an error."""

    def _boom(self, *args, **kwargs):
        raise AssertionError("The test split was used")

    __getitem__ = __len__ = __iter__ = __getattr__ = _boom


@pytest.fixture(scope="module")
def frames():
    """Fake train / val / test frames with raw + engineered columns, like data.py returns."""
    raw = fake_raw_bookings(400, seed=0)
    labels = make_split(raw, CFG)
    df = add_engineered_features(raw)
    return tuple(df[labels == s] for s in ("train", "val", "test"))


# ------------------------------------------------------------------ evaluate.py
def test_metrics_have_six_keys_in_0_1():
    y = [0, 1, 1, 0, 1, 0]
    m = classification_metrics(y, [0, 1, 0, 0, 1, 1], [0.1, 0.9, 0.4, 0.2, 0.8, 0.6])
    assert tuple(m) == METRICS
    assert all(0.0 <= v <= 1.0 for v in m.values())


def test_perfect_predictions_score_1():
    y = [0, 1, 1, 0]
    m = classification_metrics(y, y, [0.1, 0.9, 0.8, 0.2])
    assert all(v == 1.0 for v in m.values())


def test_never_predicting_canceled_gives_precision_0_not_error():
    m = classification_metrics([0, 1, 1, 0], [0, 0, 0, 0], [0.4, 0.4, 0.4, 0.4])
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["roc_auc"] == 0.5


def test_fold_summary_matches_hand_calculation():
    s = fold_summary([1, 2, 3, 4, 5])
    assert s["mean"] == 3.0
    assert s["sd"] == pytest.approx(math.sqrt(2.5))
    assert s["se"] == pytest.approx(math.sqrt(2.5) / math.sqrt(5))


def test_fold_summary_needs_two_scores():
    with pytest.raises(ValueError):
        fold_summary([0.7])


def test_confusion_matrix_png_is_written(tmp_path):
    path = save_confusion_matrix([0, 1, 1, 0], [0, 0, 0, 0], "all kept", tmp_path / "sub" / "cm.png")
    assert path.exists() and path.stat().st_size > 0


# ------------------------------------------------------------------ models registry
def test_registry_lists_the_agreed_models():
    assert set(registry.MODEL_MODULES) == {"logistic_regression", "decision_tree", "xgboost",
                                           "random_forest", "knn"}
    assert {"logistic_regression", "decision_tree", "xgboost"} <= set(registry.available_models())

def test_unknown_model_raises_value_error():
    with pytest.raises(ValueError):
        registry.get_model("svm")


def test_registered_but_missing_file_raises_clear_error(monkeypatch):
    monkeypatch.setitem(registry.MODEL_MODULES, "ghost", "src.classification.models.ghost")
    with pytest.raises(ModuleNotFoundError, match="does not exist"):
        registry.get_model("ghost")


@pytest.mark.parametrize("name", registry.available_models())
def test_model_module_follows_the_agreement(name):
    module = registry.get_model(name)
    assert module.NAME == name
    assert isinstance(module.N_ITER, int) and module.N_ITER > 0
    json.dumps(module.SEARCH_SPACE)
    pipe = module.build(42)
    assert isinstance(pipe, Pipeline) and list(pipe.named_steps) == ["prep", "model"]
    for key, values in module.SEARCH_SPACE.items():
        assert key.startswith("model__") and isinstance(values, list) and values
        clone(pipe).set_params(**{key: values[0]})


def test_search_type_follows_space_size():
    folds = [([0], [1])]
    assert isinstance(tune.make_search(registry.get_model("logistic_regression"), 42, folds), GridSearchCV)
    assert isinstance(tune.make_search(registry.get_model("xgboost"), 42, folds), RandomizedSearchCV)


# ------------------------------------------------------------------ data.py
def _summary(frames_by_name: dict, path: Path) -> Path:
    rows = [{"split": n, "rows": len(f), "cancel_rate": round(f["IsCanceled"].mean(), 4)}
            for n, f in frames_by_name.items()]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_integrity_passes_on_matching_summary(frames, tmp_path):
    named = dict(zip(("train", "val", "test"), frames))
    check_split_integrity(named, _summary(named, tmp_path / "s.csv"))


def test_integrity_fails_on_wrong_row_count(frames, tmp_path):
    named = dict(zip(("train", "val", "test"), frames))
    path = _summary(named, tmp_path / "s.csv")
    s = pd.read_csv(path)
    s.loc[s.split == "val", "rows"] += 1
    s.to_csv(path, index=False)
    with pytest.raises(RuntimeError, match="rows"):
        check_split_integrity(named, path)


def test_integrity_fails_when_a_row_is_in_two_splits(frames, tmp_path):
    train, val, test = frames
    leaky_val = pd.concat([val.iloc[1:], train.iloc[[0]]])
    named = {"train": train, "val": leaky_val, "test": test}
    with pytest.raises(RuntimeError, match="both train and val"):
        check_split_integrity(named, _summary(named, tmp_path / "s.csv"))


# ------------------------------------------------------------------ runners
def test_baseline_writes_agreed_columns_and_files(frames, tmp_path):
    train, val, _ = frames
    res = baseline.run_baseline("logistic_regression", CFG, train, val, tmp_path / "out", tmp_path / "art")
    assert list(res.columns) == EXPECTED_COLUMNS
    assert res.loc[0, "config"] == "baseline" and res.loc[0, "feature_set"] == "default"
    metric_cols = [c for c in EXPECTED_COLUMNS if c.startswith(("cv_", "val_")) and not c.endswith("_sd")]
    assert ((res[metric_cols] >= 0) & (res[metric_cols] <= 1)).all().all()
    for f in ("out/baseline/logistic_regression_results.csv",
              "out/baseline/logistic_regression_cm_val.png",
              "art/logistic_regression_baseline.joblib"):
        assert (tmp_path / f).exists(), f


def test_tune_writes_agreed_columns_and_best_json(frames, tmp_path):
    train, val, _ = frames
    res, info = tune.run_tune("logistic_regression", CFG, train, val, tmp_path / "out", tmp_path / "art")
    assert list(res.columns) == EXPECTED_COLUMNS
    assert res.loc[0, "config"] == "tuned"
    assert res.loc[0, "cv_f1_mean"] == round(info["best_cv_f1"], 4)
    saved = json.loads((tmp_path / "out/tuning/logistic_regression_best.json").read_text())
    for key in ("best_params", "best_cv_f1", "search_space", "n_iter", "scoring", "search_seconds"):
        assert key in saved
    assert saved["scoring"] == "f1"
    assert (tmp_path / "out/tuning/logistic_regression_cv_results.csv").exists()
    assert (tmp_path / "art/logistic_regression_tuned.joblib").exists()


@pytest.mark.parametrize("runner", [baseline, tune])
def test_runner_main_never_uses_the_test_split(runner, frames, tmp_path, monkeypatch):
    """main() gets a locked test split; any use of it would raise inside main()."""
    train, val, _ = frames
    monkeypatch.setattr(runner, "load_config", lambda path: CFG)
    monkeypatch.setattr(runner, "load_classification_frames", lambda cfg: (train, val, LockedTestSplit()))
    monkeypatch.setattr(runner, "output_dirs", lambda cfg: (tmp_path / "out", tmp_path / "art"))
    monkeypatch.setattr(sys, "argv", ["prog", "--model", "logistic_regression"])
    runner.main()
    folder = "baseline" if runner is baseline else "tuning"
    assert (tmp_path / "out" / folder / "logistic_regression_results.csv").exists()


# ------------------------------------------------------------------ real data
def test_real_frames_pass_integrity_check():
    if not RAW.exists() or not SPLIT_FILE.exists():
        pytest.skip("needs data/raw/H2.csv and artifacts/split_indices.csv")
    from src.classification.data import load_classification_frames
    from src.data.eda import load_config
    train, val, test = load_classification_frames(load_config())
    assert (len(train), len(val), len(test)) == (47_496, 15_833, 15_833)
    assert np.intersect1d(train.index, test.index).size == 0