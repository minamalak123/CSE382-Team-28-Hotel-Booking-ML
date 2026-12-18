import json

import joblib
import numpy as np
import pytest

from src.evaluation import save_dimred_models as sdm
from src.features.feature_lists import select_features
from tests.test_preprocess import fake_bookings

NAMES = ["logistic_regression_pca", "logistic_regression_lda", "knn_pca", "knn_lda", "lda_classifier"]


@pytest.fixture(scope="module")
def frames():
    df = fake_bookings(1200)
    return (select_features(df.iloc[:900], "classification"),
            select_features(df.iloc[900:], "classification"))


@pytest.fixture(scope="module")
def saved(frames, tmp_path_factory):
    (X_tr, y_tr), (X_va, y_va) = frames
    out = tmp_path_factory.mktemp("dimred")
    rows = sdm.save_all(sdm.build_pipelines(42), X_tr, y_tr, X_va, y_va, out)
    (out / sdm.MANIFEST).write_text(json.dumps({"sklearn_version": sdm.sklearn.__version__,
                                                "pipelines": rows}), encoding="utf-8")
    return out, rows


def test_five_pipelines_with_the_right_steps():
    pipes = sdm.build_pipelines(42)
    assert list(pipes) == NAMES
    assert [n for n, _ in pipes["knn_pca"].steps] == ["prep", "pca", "model"]
    assert [n for n, _ in pipes["logistic_regression_lda"].steps] == ["prep", "lda", "model"]
    assert [n for n, _ in pipes["lda_classifier"].steps] == ["prep", "model"]


def test_every_file_is_written(saved):
    out, rows = saved
    assert sorted(p.name for p in out.glob("*.joblib")) == sorted(f"{n}.joblib" for n in NAMES)
    assert [r["name"] for r in rows] == NAMES


def test_loaded_pipelines_predict_without_refitting(saved, frames):
    out, _ = saved
    _, (X_va, _) = frames
    for name in NAMES:
        pipe = joblib.load(out / f"{name}.joblib")
        proba = pipe.predict_proba(X_va)[:, 1]
        assert ((proba >= 0) & (proba <= 1)).all()
        assert set(np.unique(pipe.predict(X_va))) <= {0, 1}


def test_lda_reduces_to_one_input(saved):
    _, rows = saved
    inputs = {r["name"]: r["model_inputs"] for r in rows}
    assert inputs["logistic_regression_lda"] == inputs["knn_lda"] == 1
    assert inputs["knn_pca"] == inputs["logistic_regression_pca"]


def test_check_passes_on_untouched_files(saved, frames):
    out, _ = saved
    _, (X_va, y_va) = frames
    assert all(r["matches_manifest"] for r in sdm.check_saved(out, X_va, y_va))


def test_check_catches_a_swapped_file(saved, frames, tmp_path):
    out, rows = saved
    _, (X_va, y_va) = frames
    for f in out.iterdir():
        (tmp_path / f.name).write_bytes(f.read_bytes())
    (tmp_path / "knn_pca.joblib").write_bytes((out / "lda_classifier.joblib").read_bytes())
    with pytest.raises(RuntimeError):
        sdm.check_saved(tmp_path, X_va, y_va)


def test_check_rejects_another_sklearn_version(saved, frames, tmp_path):
    out, rows = saved
    _, (X_va, y_va) = frames
    (tmp_path / sdm.MANIFEST).write_text(json.dumps({"sklearn_version": "0.0.0", "pipelines": rows}),
                                         encoding="utf-8")
    with pytest.raises(RuntimeError):
        sdm.check_saved(tmp_path, X_va, y_va)
