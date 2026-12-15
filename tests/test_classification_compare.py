"""
Tests for src/classification/compare.py on fake result files (no real data needed).

Complexity: a few tiny CSV files per test; the whole file runs in about a second.
"""
import json

import numpy as np
import pandas as pd
import pytest

from src.classification import compare
from src.classification.models import MODEL_MODULES

MODELS = list(MODEL_MODULES)
SELECTION = [m for m in MODELS if m != "xgboost"]


def write_result(results_dir, model, config, f1, **extra):
    """Write one fake results file in the agreed format."""
    rng = np.random.default_rng(len(model) + len(config))
    row = {"model": model, "config": config, "feature_set": "default", "fit_seconds": 1.5}
    for m in compare.METRICS:
        row[f"cv_{m}_mean"] = f1 if m == "f1" else round(rng.uniform(0.6, 0.9), 4)
        row[f"cv_{m}_sd"] = 0.01
        row[f"val_{m}"] = f1 - 0.005 if m == "f1" else round(rng.uniform(0.6, 0.9), 4)
    row.update(extra)
    folder = results_dir / compare.CONFIG_FOLDERS[config]
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(folder / f"{model}_results.csv", index=False)


def write_selection(results_dir, model="random_forest", compared=SELECTION):
    (results_dir / "final").mkdir(parents=True, exist_ok=True)
    record = {"model": model, "config": "tuned", "models_compared": list(compared)}
    (results_dir / "final" / "selection_frozen.json").write_text(json.dumps(record))


@pytest.fixture
def full(tmp_path):
    """Every registered model x {baseline, tuned}; tuned F1 is always 0.03 higher."""
    for i, model in enumerate(MODELS):
        write_result(tmp_path, model, "baseline", 0.70 + i / 100)
        write_result(tmp_path, model, "tuned", 0.73 + i / 100)
    return tmp_path


def test_full_grid_gives_two_rows_per_model(full):
    table = compare.run(full)
    assert len(table) == 2 * len(MODELS)
    assert list(table["config"]) == ["baseline", "tuned"] * len(MODELS)


def test_without_selection_every_model_is_a_candidate(full):
    table = compare.run(full)
    assert set(table["role"]) == {"selection"}
    assert list(dict.fromkeys(table["model"])) == MODELS


def test_bonus_models_come_last_and_are_labelled(full):
    write_selection(full)
    table = compare.run(full)
    order = list(dict.fromkeys(table["model"]))
    assert order == SELECTION + ["xgboost"]
    assert set(table.loc[table["model"] == "xgboost", "role"]) == {"bonus"}
    assert set(table.loc[table["model"] != "xgboost", "role"]) == {"selection"}


def test_tick_labels_mark_selected_and_bonus():
    assert compare.tick_label("random_forest", "selection", "random_forest") == "random forest\n(selected)"
    assert compare.tick_label("xgboost", "bonus", "random_forest") == "xgboost\n(bonus)"
    assert compare.tick_label("knn", "selection", "random_forest") == "knn"


def test_gain_is_tuned_minus_baseline(full):
    table = compare.run(full)
    tuned = table[table["config"] == "tuned"]
    assert np.allclose(tuned["val_f1_gain"], 0.03)
    assert np.allclose(tuned["cv_f1_mean_gain"], 0.03)
    assert table.loc[table["config"] == "baseline", "val_f1_gain"].isna().all()


def test_outputs_are_written(full):
    write_selection(full)
    compare.run(full)
    assert (full / "compare" / "model_comparison.csv").exists()
    assert (full / "compare" / "f1_baseline_vs_tuned.png").stat().st_size > 0
    saved = pd.read_csv(full / "compare" / "model_comparison.csv")
    assert set(compare.required_columns()) | {"role"} <= set(saved.columns)


def test_missing_file_fails_unless_partial(full):
    (full / "tuning" / "knn_results.csv").unlink()
    with pytest.raises(FileNotFoundError, match="knn_results.csv"):
        compare.run(full)
    table = compare.run(full, partial=True)
    assert len(table) == 2 * len(MODELS) - 1


def test_no_results_at_all_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        compare.run(tmp_path, partial=True)


def test_wrong_config_inside_file_is_rejected(tmp_path):
    write_result(tmp_path, "knn", "baseline", 0.7)
    path = tmp_path / "baseline" / "knn_results.csv"
    pd.read_csv(path).assign(config="tuned").to_csv(path, index=False)
    with pytest.raises(ValueError, match="expected 'baseline'"):
        compare.run(tmp_path, partial=True)


def test_test_columns_are_rejected(tmp_path):
    write_result(tmp_path, "knn", "tuned", 0.7, test_f1=0.71)
    with pytest.raises(ValueError, match="test columns"):
        compare.run(tmp_path, partial=True)


def test_missing_column_is_rejected(tmp_path):
    write_result(tmp_path, "knn", "tuned", 0.7)
    path = tmp_path / "tuning" / "knn_results.csv"
    pd.read_csv(path).drop(columns="cv_f1_sd").to_csv(path, index=False)
    with pytest.raises(ValueError, match="cv_f1_sd"):
        compare.run(tmp_path, partial=True)


def test_two_rows_in_one_file_are_rejected(tmp_path):
    write_result(tmp_path, "knn", "tuned", 0.7)
    path = tmp_path / "tuning" / "knn_results.csv"
    df = pd.read_csv(path)
    pd.concat([df, df]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="expected 1 row"):
        compare.run(tmp_path, partial=True)


def test_cli_runs_in_partial_mode(tmp_path, capsys):
    write_result(tmp_path, "random_forest", "baseline", 0.80)
    compare.main(["--results-dir", str(tmp_path), "--partial"])
    out = capsys.readouterr().out
    assert "random_forest" in out and "±" in out
