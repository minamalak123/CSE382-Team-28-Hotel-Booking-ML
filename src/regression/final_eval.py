"""One-time test evaluation of the frozen ADR model.

Run (only after python -m src.regression.compare --freeze):  python -m src.regression.final_eval
Gap-constrained model (after compare --freeze-gap):  python -m src.regression.final_eval --gap-limited
  -> separate files; test_results.csv, final_model.joblib and selection_frozen.json are not touched.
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
from src.regression.compare import (FREEZE_FILE, FROZEN_SETUP, GAP_FREEZE_FILE, OUT_DIR,
                                    check_summary)
from src.regression.data import load_regression_frames, load_test_frame
from src.regression.evaluate import regression_metrics, with_prefix
from src.regression.models import BUILDERS, REFERENCES, make_pipeline
from src.regression.tune import ARTIFACT_DIR, MAX_GAP_POINTS, fold_fingerprint, load_summary

RESULTS_FILE = OUT_DIR / "test_results.csv"
MODEL_FILE = ARTIFACT_DIR / "final_model.joblib"
GAP_RESULTS_FILE = OUT_DIR / "test_results_gap_limited.csv"
GAP_MODEL_FILE = ARTIFACT_DIR / "final_model_gap_limited.joblib"
FROZEN_KEYS = ("selected_model", "best_params", "setup", "fold_fingerprint")


def load_frozen(path) -> dict:
    if not Path(path).exists():
        raise SystemExit(f"{path} not found: run python -m src.regression.compare --freeze "
                         "(or --freeze-gap for the gap-limited model) first")
    return json.loads(Path(path).read_text())


def check_frozen(frozen, summary, fingerprint, constrained=False) -> str:
    """Refuse a freeze that does not match the current models, features, folds and tuning.
    constrained=True checks a gap-limited freeze against best_constrained instead of best_params.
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
    saved = summary[name]
    if constrained:
        saved = saved["best_constrained"]
        if saved is None:
            raise SystemExit(f"{name} has no gap-limited configuration in the tuning summary")
        if (frozen.get("max_gap_points") != MAX_GAP_POINTS
                or saved["r2_gap_percentage_points"] > MAX_GAP_POINTS):
            raise SystemExit(f"the gap-limited freeze does not respect the {MAX_GAP_POINTS:g}-point limit")
    if json.loads(json.dumps(frozen["best_params"])) != json.loads(json.dumps(saved["best_params"])):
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


def evaluate_gap_test(X, y, X_test, y_test, summary, selected, seed):
    """Fit each model's gap-limited configuration (best_constrained) on train+val, score on test.
    A model with no eligible configuration gets a note and no scores."""
    rows, chosen = [], None
    for name, rec in summary.items():
        lim = rec["best_constrained"]
        row = {"kind": "tuned_gap_limited", "model": name, "selected": name == selected}
        if lim is None:
            rows.append({**row, "note": f"no eligible configuration (gap <= {MAX_GAP_POINTS:g} points)"})
            continue
        pipe = make_pipeline(name, lim["best_params"], seed).fit(X, y)
        if name == selected:
            chosen = pipe
        rows.append({**row, "note": "", "cv_r2_gap_percentage_points": lim["r2_gap_percentage_points"],
                     **with_prefix("test", regression_metrics(y_test, pipe.predict(X_test)))})
    return pd.DataFrame(rows), chosen


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="One-time test evaluation of the ADR models")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--gap-limited", action="store_true",
                   help="score the gap-limited models from selection_gap_frozen.json (separate files)")
    args = p.parse_args(argv)
    gap = args.gap_limited
    freeze_file, results_file, model_file = ((GAP_FREEZE_FILE, GAP_RESULTS_FILE, GAP_MODEL_FILE)
                                             if gap else (FREEZE_FILE, RESULTS_FILE, MODEL_FILE))

    frozen = load_frozen(freeze_file)
    if results_file.exists() and not args.overwrite:
        raise SystemExit(f"{results_file} already exists: the test set is scored once")

    cfg = load_config(CONFIG_PATH)
    train, val = load_regression_frames(cfg)
    X_train, _ = select_features(train, "regression")
    fingerprint = fold_fingerprint(X_train.index, cv_folds(train, cfg))
    summary = load_summary()
    check_summary(summary, fingerprint)
    name = check_frozen(frozen, summary, fingerprint, constrained=gap)   # all checks before test

    X, y = select_features(pd.concat([train, val]), "regression")
    X_test, y_test = select_features(load_test_frame(cfg), "regression")
    evaluate = evaluate_gap_test if gap else evaluate_test
    table, model = evaluate(X, y, X_test, y_test, summary, name, cfg["project"]["random_seed"])

    results_file.parent.mkdir(parents=True, exist_ok=True)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(results_file, index=False)
    joblib.dump(model, model_file)
    print(table[["kind", "model", "selected", "test_RMSE", "test_R2"]].to_string(index=False))


if __name__ == "__main__":
    main()
