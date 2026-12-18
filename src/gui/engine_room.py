"""6F · Engine room: hyperparameter tuning. Search space, optimisation metric, search
size, time and best configuration for every model of every task."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.gui import data
from src.gui.style import card, floor_header, note, table

REG_MODELS = ["ridge", "decision_tree", "random_forest", "xgboost", "mlp"]
CLF_MODELS = ["logistic_regression", "decision_tree", "random_forest", "knn", "xgboost"]
CLU_ALGOS = ["kmeans", "gmm", "agglomerative", "dbscan", "hdbscan"]


def short(params: dict) -> str:
    return ", ".join(f"{k.split('__')[-1]}={round(v, 4) if isinstance(v, float) else v}" for k, v in params.items())


def _round(v):
    return float(f"{v:.4g}") if isinstance(v, float) else v


def space_table(space: dict) -> pd.DataFrame:
    vals = [v if isinstance(v, str) else json.dumps([_round(x) for x in v] if isinstance(v, list) else _round(v))
            for v in space.values()]
    return pd.DataFrame({"setting": [k.split("__")[-1] for k in space], "values searched": vals})


def regression() -> None:
    summ = data.jsn("regression/tuning/tuning_summary.json")
    if not summ:
        st.info("Run `python -m src.regression.tune` first.")
        return
    first = next(iter(summ.values()))
    note(f"Goal: lowest <b>{first['optimized_metric'].upper()}</b> · {first['n_folds']}-fold CV on train only · "
         f"seed {first['seed']}. The validation and test sets are not used to choose settings.")
    rows = []
    for m in [m for m in REG_MODELS if m in summ]:
        r = summ[m]
        lim = r.get("best_constrained")
        rows.append({"model": data.nice(m), "search": r["source"], "tries": r["n_candidates"],
                     "baseline CV RMSE": round(r["default"]["best_cv"]["rmse"]["mean"], 3) if "default" in r else None,
                     "best CV RMSE": round(r["best_cv"]["rmse"]["mean"], 3),
                     "train-CV R² gap (pts)": round(r["r2_gap_percentage_points"], 2),
                     "gap-limited CV RMSE": round(lim["best_cv"]["rmse"]["mean"], 3) if lim else None,
                     "gap-limited gap (pts)": round(lim["r2_gap_percentage_points"], 2) if lim else None,
                     "fit seconds per CV fold (best)": (round(r["mean_cv_fit_seconds"], 2)
                                                        if "mean_cv_fit_seconds" in r else None),
                     "best settings": short(r["best_params"])})
    table(pd.DataFrame(rows))
    st.caption("Gap = train R² minus CV R², in percentage points (how much a model overfits). The gap-limited "
               "columns keep the best configuration of the same search whose gap is at most 5 points. "
               "Total search time was not recorded for regression; the table shows the saved mean fit time "
               "per CV fold of the best configuration.")
    pick = st.selectbox("Search space of", [m for m in REG_MODELS if m in summ], format_func=data.nice,
                        key="eng_reg")
    table(space_table(summ[pick]["search_space"]))


def classification() -> None:
    rows, best = [], {}
    for m in CLF_MODELS:
        b = data.jsn(f"classification/tuning/{m}_best.json")
        if b:
            best[m] = b
            rows.append({"model": data.nice(m), "search": b.get("search_type"), "tries": b.get("n_iter"),
                         "metric": b.get("scoring"), "folds": b.get("cv_folds"),
                         "best CV F1": round(b.get("best_cv_f1", 0), 4),
                         "seconds": round(b.get("search_seconds", 0), 1), "best settings": short(b["best_params"])})
    if not rows:
        st.info("Run `python -m src.classification.tune` first.")
        return
    note("Goal: highest <b>F1</b> (cancellations are the class we care about) · 5-fold stratified CV on train only.")
    table(pd.DataFrame(rows))
    pick = st.selectbox("Search space of", list(best), format_func=data.nice, key="eng_clf")
    table(space_table(best[pick]["search_space"]))


def clustering() -> None:
    cfg = data.config()["clustering"]
    note("No labels are used. Each grid is scored on a fixed 5,000-row sample with <b>silhouette</b> "
         "(DBSCAN / HDBSCAN: silhouette × share of rows clustered). Every configuration within 0.02 of the best "
         "is refit on 5 random 80% samples and the <b>most stable</b> one wins; groups under "
         f"{cfg['min_cluster_pct']}% of bookings are not allowed.")
    rows = []
    for a in CLU_ALGOS:
        ev = data.csv(f"clustering/{a}_tuned_eval.csv")
        grid = cfg.get(a, {})
        size = 1
        for v in grid.values():
            size *= len(v)
        rows.append({"algorithm": data.nice(a), "grid size": size,
                     "searched": "; ".join(f"{k}: {v}" for k, v in grid.items()),
                     "chosen": ev.iloc[0]["params"] if ev is not None else "not tuned yet",
                     "stability": round(ev.iloc[0]["stability_ari"], 3) if ev is not None else None})
    table(pd.DataFrame(rows))
    pick = st.selectbox("Shortlist of", CLU_ALGOS, format_func=data.nice, key="eng_clu")
    sel = data.csv(f"clustering/selection_{pick}.csv")
    if sel is not None:
        st.caption("Configurations within 0.02 of the best score, with their stability; the chosen one is the "
                   "most stable (ties: fewer clusters).")
        table(sel.round(4))


def render() -> None:
    floor_header("6F", "Engine room", "Hyperparameter tuning", "What did we search, and what won?",
                 ["Search space", "Optimisation metric", "Best configuration", "Search time",
                  "Test set kept out", "All 3 tasks"])
    c = st.columns(3)
    with c[0]:
        card("Regression", "RMSE", "random / grid search · 5-fold CV")
    with c[1]:
        card("Classification", "F1", "grid / randomized search · 5-fold CV")
    with c[2]:
        card("Clustering", "Silhouette", "grid search · then stability", tone="mid")
    st.markdown("")
    t = st.tabs(["Regression", "Classification", "Clustering"])
    with t[0]:
        regression()
    with t[1]:
        classification()
    with t[2]:
        clustering()
    st.caption("To re-run a search, use the Back office (tuning can take from 1 minute to an hour).")
