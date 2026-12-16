import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from src.data.eda import CONFIG_PATH, load_config
from src.data.split import cv_folds
from src.features.feature_lists import select_features
from src.features.preprocess import make_model_pipeline
from src.regression.ablations import _flat, make_pipeline
from src.regression.compare import FREEZE_FILE, OUT_DIR
from src.regression.data import load_regression_frames, load_test_frame
from src.regression.evaluate import subgroup_metrics
from src.regression.tune import ARTIFACT_DIR, SPECS, fold_fingerprint, load_summary

RESULTS_FILE = OUT_DIR / "test_results.csv"
MODEL_FILE = ARTIFACT_DIR / "final_model.joblib"


def load_frozen(path) -> dict:
    if not Path(path).exists():
        raise SystemExit(f"{path} not found: run python -m src.regression.compare --freeze first")
    return json.loads(Path(path).read_text())


def evaluate_test(X, y, X_test, y_test, summary, selected, seed):
    specs = [("reference", "mean_predictor", make_model_pipeline("regression", DummyRegressor())),
             ("reference", "linear_regression",
              make_model_pipeline("regression", LinearRegression()))]
    specs += [("baseline", n, SPECS[n][0](seed)) for n in summary]
    specs += [("tuned", n, make_pipeline(n, summary[n]["best_params"], seed, True)) for n in summary]
    rows, chosen = [], None
    for kind, name, pipe in specs:
        pipe.fit(X, y)
        is_selected = kind == "tuned" and name == selected
        if is_selected:
            chosen = pipe
        metrics = _flat(subgroup_metrics(y_test, pipe.predict(X_test)))
        rows.append({"kind": kind, "model": name, "selected": is_selected,
                     **{f"test_{k}": v for k, v in metrics.items()}})
    if chosen is None:
        raise ValueError(f"selected model '{selected}' has no tuning result")
    return pd.DataFrame(rows), chosen


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="One-time test evaluation of the ADR models")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    frozen = load_frozen(FREEZE_FILE)
    if RESULTS_FILE.exists() and not args.overwrite:
        raise SystemExit(f"{RESULTS_FILE} already exists: the test set is scored once")

    cfg = load_config(CONFIG_PATH)
    train, val = load_regression_frames(cfg)
    X_train, _ = select_features(train, "regression")
    fingerprint = fold_fingerprint(X_train.index, cv_folds(train, cfg))
    summary = load_summary()
    missing = [n for n in SPECS if n not in summary]
    if missing:
        raise SystemExit(f"no tuning result for {missing}")
    if fingerprint != frozen["fold_fingerprint"]:
        raise ValueError("the split or folds changed since the freeze")
    name = frozen["selected_model"]
    if summary[name]["best_params"] != frozen["best_params"]:
        raise ValueError(f"{name} was re-tuned since the freeze")

    X, y = select_features(pd.concat([train, val]), "regression")
    X_test, y_test = select_features(load_test_frame(cfg), "regression")
    table, model = evaluate_test(X, y, X_test, y_test, summary, name,
                                 cfg["project"]["random_seed"])

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_FILE, index=False)
    joblib.dump(model, MODEL_FILE)
    print(table[["kind", "model", "selected", "test_all_RMSE", "test_all_R2"]].to_string(index=False))


if __name__ == "__main__":
    main()