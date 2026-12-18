"""One-time test evaluation of the frozen ADR model.

Run (only after python -m src.regression.compare --freeze):  python -m src.regression.final_eval
Every check against the freeze file runs BEFORE the test split is loaded. A freeze file that
does not describe the current pipeline (e.g. a historical one) is rejected and left untouched.
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.data.eda import CONFIG_PATH, load_config
from src.data.split import cv_folds
from src.features.feature_lists import select_features
from src.regression.compare import FREEZE_FILE, FROZEN_SETUP, OUT_DIR, check_summary
from src.regression.data import load_regression_frames, load_test_frame
from src.regression.evaluate import regression_metrics, with_prefix
from src.regression.models import BUILDERS, REFERENCES, make_pipeline
from src.regression.tune import ARTIFACT_DIR, fold_fingerprint, load_summary

RESULTS_FILE = OUT_DIR / "test_results.csv"
MODEL_FILE = ARTIFACT_DIR / "final_model.joblib"
FROZEN_KEYS = ("selected_model", "best_params", "setup", "fold_fingerprint")


def load_frozen(path) -> dict:
    if not Path(path).exists():
        raise SystemExit(f"{path} not found: run python -m src.regression.compare --freeze first")
    return json.loads(Path(path).read_text())


def check_frozen(frozen, summary, fingerprint) -> str:
    """Refuse a freeze that does not match the current models, features, folds and tuning.
    Only reads the file; returns the selected model's name."""
    missing = [k for k in FROZEN_KEYS if k not in frozen]
    if missing:
        raise SystemExit(f"incompatible freeze file (missing {missing}); it was left unchanged: "
                         "move it away and run compare --freeze")
    name = frozen["selected_model"]
    if name not in BUILDERS:
        raise SystemExit(f"frozen model '{name}' is not one of the current models {list(BUILDERS)}")
    if frozen["setup"] != FROZEN_SETUP:
        raise SystemExit(f"frozen feature setup {frozen['setup']} is not the current {FROZEN_SETUP}")
    if frozen["fold_fingerprint"] != fingerprint:
        raise SystemExit("the split or folds changed since the freeze")
    if json.loads(json.dumps(frozen["best_params"])) != json.loads(json.dumps(summary[name]["best_params"])):
        raise SystemExit(f"{name} was re-tuned since the freeze")
    return name


def evaluate_test(X, y, X_test, y_test, summary, selected, seed):
    """Fit on train+val, score on test: 2 references, then the default and tuned version of
    every tuned model. Returns the table and the fitted selected model."""
    if selected not in summary:
        raise ValueError(f"selected model '{selected}' has no tuning result")
    specs = [("reference", n, build()) for n, build in REFERENCES.items()]
    specs += [("default", n, make_pipeline(n, {}, seed)) for n in summary]
    specs += [("tuned_unrestricted", n, make_pipeline(n, summary[n]["best_params"], seed))
              for n in summary]
    rows, chosen = [], None
    for kind, name, pipe in specs:
        pipe.fit(X, y)
        is_selected = kind == "tuned_unrestricted" and name == selected
        if is_selected:
            chosen = pipe
        rows.append({"kind": kind, "model": name, "selected": is_selected,
                     **with_prefix("test", regression_metrics(y_test, pipe.predict(X_test)))})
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
    check_summary(summary, fingerprint)
    name = check_frozen(frozen, summary, fingerprint)       # all checks before the test split

    X, y = select_features(pd.concat([train, val]), "regression")
    X_test, y_test = select_features(load_test_frame(cfg), "regression")
    table, model = evaluate_test(X, y, X_test, y_test, summary, name, cfg["project"]["random_seed"])

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_FILE, index=False)
    joblib.dump(model, MODEL_FILE)
    print(table[["kind", "model", "selected", "test_RMSE", "test_R2"]].to_string(index=False))


if __name__ == "__main__":
    main()
