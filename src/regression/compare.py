"""Compare the ADR models on CV (reused from tune.py) and on the validation split.

Run:  python -m src.regression.compare            -> the three comparison reports, no freeze
      python -m src.regression.compare --freeze   -> later, only writes selection_frozen.json
      python -m src.regression.compare --freeze-gap -> only writes selection_gap_frozen.json
The test split is never loaded here.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data.eda import CONFIG_PATH, load_config
from src.data.split import cv_folds
from src.features.feature_lists import select_features
from src.regression.data import load_regression_frames
from src.regression.diagnostics import matched_mask
from src.regression.evaluate import (cv_columns, cv_scores, regression_metrics, saved_scores,
                                     time_fit_predict, with_prefix)
from src.regression.models import BUILDERS, REFERENCES, make_pipeline
from src.regression.tune import MAX_GAP_POINTS, fold_fingerprint, load_summary

OUT_DIR = Path("outputs/regression")
DIAG_DIR = OUT_DIR / "diagnostics"
MAIN_FILE = OUT_DIR / "comparison_val.csv"
GAP_FILE = OUT_DIR / "comparison_gap_val.csv"
MATCHED_FILE = DIAG_DIR / "val_matched_vs_unmatched.csv"
FREEZE_FILE = OUT_DIR / "selection_frozen.json"
GAP_FREEZE_FILE = OUT_DIR / "selection_gap_frozen.json"     # second final model (TA feedback)
NEEDED_BEFORE_FREEZE = [MAIN_FILE, *(OUT_DIR / "ablations" / f for f in (
    "year_ablation_paired.csv", "strict_features_ablation.csv", "temporal_year_stress.csv"))]

FROZEN_SETUP = {"feature_set": "standard", "year_in_features": True}   # what final_eval rebuilds
RECORD_KEYS = ("best_params", "best_cv", "r2_gap_percentage_points", "mean_cv_fit_seconds",
               "default", "best_constrained", "fold_fingerprint")
RULE = ("one-standard-error rule on mean CV RMSE over the unrestricted tuned models: keep every "
        "model within one SE of the lowest mean, then take the lowest mean CV fit time. "
        "No gap filter; validation and test scores are not used.")
GAP_RULE = (f"lowest mean CV RMSE among all tuning candidates whose train-vs-CV R2 gap is at most "
            f"{MAX_GAP_POINTS:g} percentage points (each model's saved best_constrained). "
            "Validation and test scores are not used.")


def check_summary(summary: dict, fingerprint: str) -> None:
    """The saved tuning results must be the current five models, format and folds."""
    if set(summary) != set(BUILDERS):
        raise SystemExit(f"tuning summary has {sorted(summary)}, expected {list(BUILDERS)}: "
                         "re-run python -m src.regression.tune")
    for name, rec in summary.items():
        missing = [k for k in RECORD_KEYS if k not in rec]
        if missing:
            raise SystemExit(f"{name}: old tuning format (missing {missing}); re-run tune.py")
        if rec["fold_fingerprint"] != fingerprint:
            raise ValueError(f"{name}: tuning used different folds or rows; re-run tune.py")


def _entry(kind, model, source, params, scores, note="") -> dict:
    return {"kind": kind, "model": model, "source": source, "params": params,
            "scores": scores, "note": note}


def main_entries(summary, X, y, folds) -> list:
    """12 entries: 2 references (fresh CV), 5 defaults and 5 unrestricted tuned (saved CV)."""
    entries = [_entry("reference", n, "fresh_cv", {}, cv_scores(build(), X, y, folds))
               for n, build in REFERENCES.items()]
    for name in BUILDERS:
        rec = summary[name]["default"]
        entries.append(_entry("default", name, rec["source"], rec["best_params"], saved_scores(rec)))
    for name in BUILDERS:
        rec = summary[name]
        entries.append(_entry("tuned_unrestricted", name, rec["source"], rec["best_params"],
                              saved_scores(rec)))
    return entries


def gap_entries(summary) -> list:
    """Per model: the unrestricted winner and the best candidate with gap <= MAX_GAP_POINTS."""
    entries = []
    for name in BUILDERS:
        rec, lim = summary[name], summary[name]["best_constrained"]
        entries.append(_entry("tuned_unrestricted", name, rec["source"], rec["best_params"],
                              saved_scores(rec)))
        if lim is None:
            entries.append(_entry("tuned_gap_limited", name, "", None, None,
                                  f"no eligible configuration (gap <= {MAX_GAP_POINTS:g} points)"))
        else:
            same = lim["best_params"] == rec["best_params"]
            entries.append(_entry("tuned_gap_limited", name, lim["source"], lim["best_params"],
                                  saved_scores(lim), "same as unrestricted" if same else ""))
    return entries


def _pipeline(model, params, seed):
    if model in REFERENCES:
        return REFERENCES[model]()
    return make_pipeline(model, params, seed)


def evaluate_entries(entries, X, y, X_val, y_val, seed, fingerprint, cache=None):
    """Refit each entry on the whole training split and score it on validation.
    Identical model + params are fitted once (the cache)."""
    cache = {} if cache is None else cache
    rows, preds = [], {}
    for e in entries:
        row = {"kind": e["kind"], "model": e["model"], "source": e["source"],
               "hyperparameters": json.dumps(e["params"], sort_keys=True, default=str),
               "note": e["note"]}
        if e["params"] is None:                              # no eligible configuration
            rows.append({**row, "fold_fingerprint": fingerprint})
            continue
        key = (e["model"], row["hyperparameters"])
        if key not in cache:
            pipe, pred, fit_s, ms = time_fit_predict(_pipeline(e["model"], e["params"], seed),
                                                     X, y, X_val)
            cols = {**with_prefix("train", regression_metrics(y, pipe.predict(X))),
                    **with_prefix("val", regression_metrics(y_val, pred)),
                    "refit_seconds": fit_s, "predict_ms_per_1000": ms}
            cache[key] = (cols, pred)
        cols, preds[(e["kind"], e["model"])] = cache[key]
        rows.append({**row, "cv_source": "tuning" if e["source"] != "fresh_cv" else "fresh",
                     **cv_columns(e["scores"]), **cols, "fold_fingerprint": fingerprint})
    return pd.DataFrame(rows), preds


def matched_report(y_val, preds, matched) -> pd.DataFrame:
    """Validation metrics for rows whose inputs also occur in train (matched) and the rest."""
    y_val, rows = pd.Series(y_val).to_numpy(), []
    for (kind, model), pred in preds.items():
        for group, m in (("matched", matched), ("unmatched", ~matched), ("all", matched | ~matched)):
            rows.append({"kind": kind, "model": model, "group": group, "n": int(m.sum()),
                         **regression_metrics(y_val[m], pred[m])})
    return pd.DataFrame(rows)


def select_model(table):
    """One-SE rule on the unrestricted tuned rows. Returns (chosen row, models in the pool, cutoff)."""
    tuned = table[table["kind"] == "tuned_unrestricted"]
    best = tuned.loc[tuned["cv_RMSE_mean"].idxmin()]
    cutoff = float(best["cv_RMSE_mean"] + best["cv_RMSE_se"])
    pool = tuned[tuned["cv_RMSE_mean"] <= cutoff]
    return pool.loc[pool["cv_fit_seconds"].idxmin()], pool["model"].tolist(), cutoff


def freeze(summary, fingerprint, n_train, path=FREEZE_FILE, table_file=MAIN_FILE,
           needed=NEEDED_BEFORE_FREEZE) -> dict:
    """Write the selection once, from the saved comparison table (nothing is refitted)."""
    missing = [str(p) for p in needed if not Path(p).exists()]
    if missing:
        raise SystemExit(f"run compare, the ablations and the temporal test first; missing: {missing}")
    if Path(path).exists():
        raise FileExistsError(f"{path} already exists; the freeze is write-once")
    table = pd.read_csv(table_file)
    if set(table["fold_fingerprint"]) != {fingerprint}:
        raise ValueError(f"{table_file} was made with other folds; re-run compare")
    chosen, pool, cutoff = select_model(table)
    name = chosen["model"]
    if json.loads(chosen["hyperparameters"]) != json.loads(json.dumps(summary[name]["best_params"])):
        raise ValueError(f"{name} was re-tuned after {table_file} was made; re-run compare")
    record = {"selected_model": name, "best_params": summary[name]["best_params"],
              "setup": FROZEN_SETUP,
              "rule": RULE, "one_se_cutoff": cutoff, "models_within_one_se": pool,
              **{k: float(chosen[k]) for k in ("cv_RMSE_mean", "cv_RMSE_se", "cv_MAE_mean",
                                               "cv_R2_mean", "r2_gap_percentage_points")},
              "fold_fingerprint": fingerprint, "n_train_rows": int(n_train),
              "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    Path(path).write_text(json.dumps(record, indent=2, default=str))
    return record


def select_gap_model(summary) -> str:
    """Gap-constrained rule from the tuning summary only (CV scores): the model whose
    best_constrained candidate has the lowest mean CV RMSE."""
    eligible = {name: rec["best_constrained"] for name, rec in summary.items()
                if rec["best_constrained"] is not None
                and rec["best_constrained"]["r2_gap_percentage_points"] <= MAX_GAP_POINTS}
    if not eligible:
        raise SystemExit(f"no model has a candidate with gap <= {MAX_GAP_POINTS:g} points")
    return min(eligible, key=lambda n: eligible[n]["best_cv"]["rmse"]["mean"])


def freeze_gap(summary, fingerprint, n_train, path=GAP_FREEZE_FILE) -> dict:
    """Write the gap-constrained selection once. selection_frozen.json is not touched."""
    if Path(path).exists():
        raise FileExistsError(f"{path} already exists; the freeze is write-once")
    name = select_gap_model(summary)
    lim = summary[name]["best_constrained"]
    cv = lim["best_cv"]
    record = {"selected_model": name, "best_params": lim["best_params"], "setup": FROZEN_SETUP,
              "rule": GAP_RULE, "max_gap_points": MAX_GAP_POINTS,
              "r2_gap_percentage_points": lim["r2_gap_percentage_points"],
              "cv_RMSE_mean": cv["rmse"]["mean"], "cv_RMSE_se": cv["rmse"]["se"],
              "cv_MAE_mean": cv["mae"]["mean"], "cv_MAE_se": cv["mae"]["se"],
              "cv_R2_mean": cv["r2"]["mean"], "cv_R2_se": cv["r2"]["se"],
              "fold_fingerprint": fingerprint, "n_train_rows": int(n_train),
              "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    Path(path).write_text(json.dumps(record, indent=2, default=str))
    return record


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Compare the ADR regression models")
    p.add_argument("--freeze", action="store_true",
                   help="only write selection_frozen.json from the saved comparison")
    p.add_argument("--freeze-gap", action="store_true",
                   help="only write selection_gap_frozen.json from the tuning summary")
    args = p.parse_args(argv)

    cfg = load_config(CONFIG_PATH)
    seed = cfg["project"]["random_seed"]
    train, val = load_regression_frames(cfg)                # test is never loaded here
    X, y = select_features(train, "regression")
    X_val, y_val = select_features(val, "regression")
    folds = cv_folds(train, cfg)
    fingerprint = fold_fingerprint(X.index, folds)
    summary = load_summary()
    check_summary(summary, fingerprint)
    print(f"rows: train {len(X)}, val {len(X_val)}; folds {fingerprint}")

    if args.freeze:
        rec = freeze(summary, fingerprint, len(X))
        print(f"Frozen {rec['selected_model']} -> {FREEZE_FILE}")
        return
    if args.freeze_gap:
        rec = freeze_gap(summary, fingerprint, len(X))
        print(f"Frozen gap-constrained {rec['selected_model']} (CV RMSE {rec['cv_RMSE_mean']:.3f}, "
              f"gap {rec['r2_gap_percentage_points']:.2f}) -> {GAP_FREEZE_FILE}")
        return

    cache = {}
    table, preds = evaluate_entries(main_entries(summary, X, y, folds), X, y, X_val, y_val,
                                    seed, fingerprint, cache)
    gap_table, _ = evaluate_entries(gap_entries(summary), X, y, X_val, y_val,
                                    seed, fingerprint, cache)
    matched = matched_report(y_val, preds, matched_mask(train, val).to_numpy())

    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(MAIN_FILE, index=False)
    gap_table.to_csv(GAP_FILE, index=False)
    matched.to_csv(MATCHED_FILE, index=False)

    show = ["kind", "model", "cv_RMSE_mean", "cv_RMSE_se", "r2_gap_percentage_points",
            "train_RMSE", "val_RMSE", "val_R2"]
    pd.set_option("display.width", 200)
    print(table[show].round(3).to_string(index=False))
    print(gap_table[[*show, "note"]].round(3).to_string(index=False))
    chosen, pool, cutoff = select_model(table)
    print(f"One-SE rule (provisional, not frozen): {chosen['model']} "
          f"(cutoff {cutoff:.3f}, within one SE: {pool})")
    print(f"Saved {MAIN_FILE}, {GAP_FILE}, {MATCHED_FILE}")


if __name__ == "__main__":
    main()
