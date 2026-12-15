import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.classification.baseline import output_dirs
from src.classification.models import MODEL_MODULES
from src.data.eda import CONFIG_PATH, load_config

RULE = ("Highest val F1 among tuned models; ties broken by higher cv_f1_mean, then lower "
        "fit_seconds. Decided from train-CV and val only, before any test-set evaluation.")
DEFAULT_THRESHOLD = 0.5
SORT_KEYS = ["val_f1", "cv_f1_mean", "fit_seconds"]
SORT_ASCENDING = [False, False, True]


def load_tuned_results(tuning_dir: Path, names: list[str], allow_missing: bool) -> pd.DataFrame:
    """One row per model from tuning/<NAME>_results.csv (config=tuned)."""
    found = [n for n in names if (tuning_dir / f"{n}_results.csv").exists()]
    missing = sorted(set(names) - set(found))
    if missing and not allow_missing:
        raise FileNotFoundError(f"No tuned results for {missing}. Run tune.py for them "
                                f"(or merge Omar's branch), or use --preview.")
    if not found:
        raise FileNotFoundError(f"No tuned results in {tuning_dir}")
    table = pd.concat([pd.read_csv(tuning_dir / f"{n}_results.csv") for n in found],
                      ignore_index=True)
    if not (table["config"] == "tuned").all():
        raise ValueError("tuning results must all have config == 'tuned'")
    return table


def rank_candidates(table: pd.DataFrame) -> pd.DataFrame:
    """Candidates sorted by the selection rule; the first row is the winner."""
    return table.sort_values(SORT_KEYS, ascending=SORT_ASCENDING).reset_index(drop=True)


def build_selection(ranked: pd.DataFrame, tuning_dir: Path) -> dict:
    """The frozen selection record (v2 keys first, then the evidence)."""
    winner = ranked.iloc[0]
    best = json.loads((tuning_dir / f"{winner['model']}_best.json").read_text())
    candidates = ranked[["model", "val_f1", "cv_f1_mean", "cv_f1_sd", "fit_seconds"]]
    return {
        "model": winner["model"],
        "config": "tuned",
        "best_params": best["best_params"],
        "cv_f1_mean": float(winner["cv_f1_mean"]),
        "val_f1": float(winner["val_f1"]),
        "threshold": DEFAULT_THRESHOLD,
        "threshold_source": "default 0.5",
        "cv_f1_sd": float(winner["cv_f1_sd"]),
        "rule": RULE,
        "candidates": candidates.to_dict(orient="records"),
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
    }


def select(out_dir: Path, names: list[str], preview: bool = False) -> dict:
    """Rank the tuned models and (unless preview) write final/selection_frozen.json."""
    final_dir = out_dir / "final"
    if (final_dir / "test_results.csv").exists():
        raise RuntimeError("final/test_results.csv exists: the test set was already used, "
                           "so the selection is frozen and cannot be changed.")
    tuning_dir = out_dir / "tuning"
    ranked = rank_candidates(load_tuned_results(tuning_dir, names, allow_missing=preview))
    selection = build_selection(ranked, tuning_dir)
    selection["models_compared"] = list(names)
    if not preview:
        final_dir.mkdir(parents=True, exist_ok=True)
        (final_dir / "selection_frozen.json").write_text(json.dumps(selection, indent=2))
    return selection


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze the deployed classification model")
    parser.add_argument("--preview", action="store_true",
                        help="rank whatever tuned results exist; write nothing")
    parser.add_argument("--models", nargs="+", metavar="NAME",
                        help="models to choose from (default: all registered models)")
    args = parser.parse_args()

    names = args.models or list(MODEL_MODULES)
    unknown = sorted(set(names) - set(MODEL_MODULES))
    if unknown:
        parser.error(f"unknown model(s) {unknown}; registered: {list(MODEL_MODULES)}")

    out_dir, _ = output_dirs(load_config(CONFIG_PATH))
    selection = select(out_dir, names, preview=args.preview)
    print(pd.DataFrame(selection["candidates"]).to_string(index=False))
    print(f"\nSelected: {selection['model']}  (val F1 {selection['val_f1']:.4f}, "
          f"CV F1 {selection['cv_f1_mean']:.4f} +/- {selection['cv_f1_sd']:.4f}, "
          f"threshold {selection['threshold']})")
    if args.preview:
        print("PREVIEW only: nothing written. Run without --preview once all chosen models are tuned.")
    else:
        print(f"Frozen: {out_dir / 'final' / 'selection_frozen.json'}")


if __name__ == "__main__":
    main()