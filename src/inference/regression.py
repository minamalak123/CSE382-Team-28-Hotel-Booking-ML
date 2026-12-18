"""ADR prediction with the deployed regression model.

Two frozen choices exist, each fitted on train + validation exactly as
src/regression/final_eval.py fits it:

    "main"         selection_frozen.json      lowest CV RMSE (one-SE rule)  -> final_model.joblib
    "gap_limited"  selection_gap_frozen.json  lowest CV RMSE among configurations whose
                                              train-vs-CV R2 gap is <= 5 points
                                                                -> final_model_gap_limited.joblib

final_eval.py saves each artifact when it scores the test set. build_regression_artifact()
rebuilds the SAME pipeline without touching the test split, for a machine where
final_eval.py has not been run (artifacts are not in the ZIP).

    python -m src.inference.regression --build                 # main model, 1-5 min
    python -m src.inference.regression --build --gap-limited   # gap-limited model
    python -m src.inference.regression                         # predict the examples
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from src.data.eda import CONFIG_PATH, load_config
from src.features.feature_lists import select_features
from src.inference.booking import EXAMPLES, task_input, with_adr

VARIANTS = {  # name: (freeze file, artifact, metadata, test results, how to freeze)
    "main": (Path("outputs/regression/selection_frozen.json"), Path("artifacts/regression/final_model.joblib"),
             Path("artifacts/regression/final_model_meta.json"), Path("outputs/regression/test_results.csv"),
             "--freeze"),
    "gap_limited": (Path("outputs/regression/selection_gap_frozen.json"),
                    Path("artifacts/regression/final_model_gap_limited.joblib"),
                    Path("artifacts/regression/final_model_gap_limited_meta.json"),
                    Path("outputs/regression/test_results_gap_limited.csv"), "--freeze-gap"),
}
FREEZE_FILE, ARTIFACT, META, TEST_RESULTS, _ = VARIANTS["main"]


def _check(variant: str) -> None:
    if variant not in VARIANTS:
        raise ValueError(f"unknown regression variant {variant!r}, expected one of {list(VARIANTS)}")


def frozen_selection(variant: str = "main") -> dict:
    _check(variant)
    path, how = VARIANTS[variant][0], VARIANTS[variant][4]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run python -m src.regression.compare {how}")
    return json.loads(path.read_text())


def has_variant(variant: str) -> bool:
    """The frozen choice exists (its artifact may still need building)."""
    return VARIANTS[variant][0].exists()


def available() -> list[str]:
    """Variants whose saved artifact is ready to predict."""
    return [v for v, files in VARIANTS.items() if files[1].exists()]


def build_regression_artifact(cfg: dict | None = None, variant: str = "main") -> dict:
    """Fit the frozen model on train + val (as final_eval.py does) and save it.
    The test split is never loaded here."""
    from src.regression.data import load_regression_frames
    from src.regression.models import make_pipeline

    _check(variant)
    cfg = cfg or load_config(CONFIG_PATH)
    frozen = frozen_selection(variant)
    artifact, meta_file = VARIANTS[variant][1], VARIANTS[variant][2]
    train, val = load_regression_frames(cfg)
    X, y = select_features(pd.concat([train, val]), "regression")
    pipe = make_pipeline(frozen["selected_model"], frozen["best_params"],
                         cfg["project"]["random_seed"]).fit(X, y)
    artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, artifact)
    meta = {"model": frozen["selected_model"], "variant": variant,
            "trained_on": f"train + validation ({len(X)} rows)",
            "rule": frozen.get("rule"), "created_at": datetime.now().isoformat(timespec="seconds")}
    meta_file.write_text(json.dumps(meta, indent=2))
    load_regression.cache_clear()
    return meta


@lru_cache(maxsize=2)
def load_regression(variant: str = "main"):
    """The saved pipeline (loaded once). Never trains."""
    _check(variant)
    artifact = VARIANTS[variant][1]
    if not artifact.exists():
        flag = " --gap-limited" if variant == "gap_limited" else ""
        raise FileNotFoundError(f"{artifact} not found. Create it once with: "
                                f"python -m src.inference.regression --build{flag}")
    return joblib.load(artifact)


def selected_test_scores(variant: str = "main") -> dict:
    """The chosen model's one-time test scores, if final_eval.py has run."""
    _check(variant)
    path = VARIANTS[variant][3]
    if not path.exists():
        return {}
    t = pd.read_csv(path)
    row = t[t["selected"].astype(str) == "True"]
    return {} if row.empty else {c: float(row.iloc[0][c]) for c in t.columns if c.startswith("test_")}


def predict_adr(booking: dict, variant: str = "main") -> dict:
    """Predicted average daily rate for one booking. The booking's own ADR (if any) is
    ignored: it is the target here."""
    X = task_input(with_adr(booking, None), "regression")
    adr = float(load_regression(variant).predict(X)[0])
    return {"adr": max(adr, 0.0), "model": frozen_selection(variant)["selected_model"], "variant": variant}


def main() -> None:
    ap = argparse.ArgumentParser(description="ADR prediction with the deployed model")
    ap.add_argument("--build", action="store_true", help="create the artifact (run once)")
    ap.add_argument("--gap-limited", action="store_true",
                    help="use the gap-limited choice (selection_gap_frozen.json) instead of the main one")
    args = ap.parse_args()
    variant = "gap_limited" if args.gap_limited else "main"
    if args.build:
        meta = build_regression_artifact(variant=variant)
        print(f"Saved {variant} {meta['model']} ({meta['trained_on']}) -> {VARIANTS[variant][1]}")
        return
    for name, booking in EXAMPLES.items():
        print(f"{name:30s} predicted ADR ({variant}) = {predict_adr(booking, variant)['adr']:.2f}")


if __name__ == "__main__":
    main()
