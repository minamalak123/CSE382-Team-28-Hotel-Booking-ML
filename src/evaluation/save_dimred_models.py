"""
save_dimred_models.py - fit and save the classification PCA / LDA pipelines (spec section 5).

Uses the same model settings as dimred_experiment.py, so the saved pipelines are the ones
behind outputs/dimred/dimred_comparison_classification.csv. Every pipeline is fitted on
train only, saved with joblib, loaded back and checked against the in-memory predictions.

Saved to artifacts/dimred/classification/ (git-ignored, kept out of the submission ZIP):
  logistic_regression_pca.joblib   logistic_regression_lda.joblib
  knn_pca.joblib                   knn_lda.joblib
  lda_classifier.joblib            manifest.json

Run:    python -m src.evaluation.save_dimred_models
Check:  python -m src.evaluation.save_dimred_models --check   (loads only, no refit)

Complexity (n train rows, q val rows, p = 107 prepared columns, r = 38 PCs or 1 LDA axis):
  PCA fit   O(n · p² + p³)      LDA fit O(n · p² + p³)      LogReg fit O(iterations · n · r)
  KNN fit   O(n · r) to store   KNN predict O(q · n · r)
  Space     the KNN files hold the n reduced train rows, O(n · r)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from src.classification.train_cancel_baseline import score_split
from src.data.eda import CONFIG_PATH, load_config, load_h2
from src.data.split import clean_rows, load_split
from src.evaluation.dimred_experiment import _models
from src.features.dim_reduction import make_reduced_pipeline
from src.features.feature_lists import add_engineered_features, select_features

TASK = "classification"
OUT_DIR = Path("artifacts/dimred/classification")
MANIFEST = "manifest.json"


def build_pipelines(seed: int) -> dict:
    pipes = {f"{name}_{kind}": make_reduced_pipeline(TASK, factory(), kind, seed)
             for name, factory in _models(TASK, seed).items() for kind in ("pca", "lda")}
    pipes["lda_classifier"] = make_reduced_pipeline(
        TASK, LinearDiscriminantAnalysis(solver="svd"), "none", seed)
    return pipes


def labels_hash(pipe, X) -> str:
    labels = np.asarray(pipe.predict(X), dtype=np.int8)
    return hashlib.sha256(labels.tobytes()).hexdigest()[:16]


def same_predictions(a, b, X) -> bool:
    return (np.array_equal(a.predict(X), b.predict(X))
            and np.allclose(a.predict_proba(X), b.predict_proba(X), rtol=0, atol=1e-12))


def save_all(pipes: dict, X_tr, y_tr, X_va, y_va, out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, pipe in pipes.items():
        pipe.fit(X_tr, y_tr)
        path = out_dir / f"{name}.joblib"
        joblib.dump(pipe, path)
        loaded = joblib.load(path)
        if not same_predictions(pipe, loaded, X_va):
            raise RuntimeError(f"{path} predicts differently after loading")
        rows.append({"name": name, "file": path.name,
                     "steps": [step for step, _ in loaded.steps],
                     "model_inputs": int(loaded[:-1].transform(X_va.head(2)).shape[1]),
                     "val_f1": round(float(score_split(loaded, X_va, y_va)["f1"]), 4),
                     "val_labels_sha256": labels_hash(loaded, X_va),
                     "size_mb": round(path.stat().st_size / 2**20, 2)})
    return rows


def check_saved(out_dir: Path, X_va, y_va) -> list[dict]:
    manifest = json.loads((out_dir / MANIFEST).read_text(encoding="utf-8"))
    if manifest["sklearn_version"] != sklearn.__version__:
        raise RuntimeError(f"saved with scikit-learn {manifest['sklearn_version']}, "
                           f"running {sklearn.__version__}")
    rows = []
    for entry in manifest["pipelines"]:
        loaded = joblib.load(out_dir / entry["file"])
        f1 = round(float(score_split(loaded, X_va, y_va)["f1"]), 4)
        ok = f1 == entry["val_f1"] and labels_hash(loaded, X_va) == entry["val_labels_sha256"]
        if not ok:
            raise RuntimeError(f"{entry['file']} no longer matches the manifest")
        rows.append({"name": entry["name"], "val_f1": f1, "matches_manifest": ok})
    return rows


def load_frames(cfg: dict):
    df = add_engineered_features(clean_rows(load_h2(Path(cfg["paths"]["raw_data"])),
                                            cfg["data"]["max_valid_adr"]))
    train, val, _ = load_split(df)
    return select_features(train, TASK), select_features(val, TASK)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--check", action="store_true", help="load the saved files and re-check, no refit")
    args = ap.parse_args(argv)

    cfg = load_config(CONFIG_PATH)
    seed = cfg["project"]["random_seed"]
    (X_tr, y_tr), (X_va, y_va) = load_frames(cfg)

    if args.check:
        for row in check_saved(args.out_dir, X_va, y_va):
            print(f"{row['name']:<26} val F1 {row['val_f1']:.4f}  same as when saved")
        return

    rows = save_all(build_pipelines(seed), X_tr, y_tr, X_va, y_va, args.out_dir)
    manifest = {"task": TASK, "created_at": datetime.now().isoformat(timespec="seconds"),
                "seed": seed, "sklearn_version": sklearn.__version__, "train_rows": len(X_tr),
                "fitted_on": "train split only", "pipelines": rows}
    (args.out_dir / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for row in rows:
        print(f"{row['name']:<26} {row['model_inputs']:>3} inputs  val F1 {row['val_f1']:.4f}  "
              f"{row['size_mb']:>6.2f} MB  reload OK")
    print(f"saved {len(rows)} pipelines to {args.out_dir}")


if __name__ == "__main__":
    main()
