"""
Tests for src/classification/compare.py on fake result files (no real data needed).

Complexity: a few tiny CSV files per test; the whole file runs in about a second.
"""
import numpy as np
import pandas as pd
import pytest

from src.classification import compare

MODELS = compare.MODEL_ORDER


def write_result(results_dir, model, config, f1, **extra):
    """Write one fake results file in the agreed v2 format."""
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


@pytest.fixture
def full(tmp_path):
    """All 4 models x {baseline, tuned}; tuned F1 is always 0.03 higher."""
    for i, model in enumerate(MODELS):
        write_result(tmp_path, model, "baseline", 0.70 + i / 100)
        write_result(tmp_path, model, "tuned", 0.73 + i / 100)
    return tmp_path


def test_full_grid_gives_eight_rows_in_fixed_order(full):
    table = compare.run(full)
    assert len(table) == 8
    assert list(table["model"]) == [m for m in MODELS for _ in range(2)]
    assert list(table["config"]) == ["baseline", "tuned"] * 4


def test_gain_is_tuned_minus_baseline(full):
    table = compare.run(full)
    tuned = table[table["config"] == "tuned"]
    assert np.allclose(tuned["val_f1_gain"], 0.03)
    assert np.allclose(tuned["cv_f1_mean_gain"], 0.03)
    assert table.loc[table["config"] == "baseline", "val_f1_gain"].isna().all()


def test_outputs_are_written(full):
    compare.run(full)
    assert (full / "compare" / "model_comparison.csv").exists()
    assert (full / "compare" / "f1_baseline_vs_tuned.png").stat().st_size > 0
    saved = pd.read_csv(full / "compare" / "model_comparison.csv")
    assert set(compare.required_columns()) <= set(saved.columns)


def test_missing_file_fails_unless_partial(full):
    (full / "tuning" / "knn_results.csv").unlink()
    with pytest.raises(FileNotFoundError, match="knn_results.csv"):
        compare.run(full)
    table = compare.run(full, partial=True)
    assert len(table) == 7


def test_no_results_at_all_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        compare.run(tmp_path, partial=True)


def test_wrong_config_inside_file_is_rejected(tmp_path):
    write_result(tmp_path, "knn", "baseline", 0.7)
    (tmp_path / "baseline" / "knn_results.csv").rename(tmp_path / "baseline" / "keep.csv")
    pd.read_csv(tmp_path / "baseline" / "keep.csv").assign(config="tuned").to_csv(
        tmp_path / "baseline" / "knn_results.csv", index=False)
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
