"""B · Back office: which saved artifacts exist, build the missing ones, and run any
pipeline step (train, tune, evaluate, cluster) from the app with a live log."""
from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src.gui import data
from src.gui.style import floor_header, note, table

ARTIFACTS = [
    ("Train/val/test split", "artifacts/split_indices.csv", "split"),
    ("Classification model (IsCanceled)", "artifacts/classification/final_pipeline.joblib", "clf_build"),
    ("Regression model (ADR)", "artifacts/regression/final_model.joblib", "reg_build"),
    ("Regression model (ADR, gap-limited) · optional", "artifacts/regression/final_model_gap_limited.joblib",
     "reg_build_gap"),
    ("Clustering model (GMM, tuned)", "artifacts/gmm_tuned.joblib", "tune_gmm"),
    ("Clustering model (K-Means, tuned) · optional", "artifacts/kmeans_tuned.joblib", "tune_kmeans"),
]

# Only these commands can be started from the app (no free-text shell).
COMMANDS = {
    "split": ("Make the team split (once)", ["src.data.split"], "seconds"),
    "eda": ("Data understanding + EDA plots", ["src.data.eda"], "< 1 min"),
    "clf_build": ("Build the classification model from the frozen selection", ["src.classification.predict", "--build"], "~1 min"),
    "reg_build": ("Build the regression model from the frozen selection", ["src.inference.regression", "--build"], "1-5 min"),
    "reg_build_gap": ("Build the gap-limited regression model", ["src.inference.regression", "--build", "--gap-limited"], "< 1 min"),
    "kmeans": ("Clustering baseline: K-Means", ["src.clustering.kmeans_baseline"], "< 1 min"),
    "gmm": ("Clustering baseline: GMM", ["src.clustering.gmm_baseline"], "< 1 min"),
    "agglomerative": ("Clustering baseline: Agglomerative", ["src.clustering.agglomerative_baseline"], "< 1 min"),
    "dbscan": ("Clustering baseline: DBSCAN", ["src.clustering.dbscan_baseline"], "~2 min"),
    "hdbscan": ("Clustering baseline: HDBSCAN", ["src.clustering.hdbscan_baseline"], "~2 min"),
    "tune_kmeans": ("Tune K-Means", ["src.clustering.tune", "kmeans"], "1-2 min"),
    "tune_agglomerative": ("Tune Agglomerative", ["src.clustering.tune", "agglomerative"], "1-2 min"),
    "tune_gmm": ("Tune GMM (deployed segment model)", ["src.clustering.tune", "gmm"], "~10-20 min"),
    "tune_dbscan": ("Tune DBSCAN", ["src.clustering.tune", "dbscan"], "~15 min"),
    "tune_hdbscan": ("Tune HDBSCAN", ["src.clustering.tune", "hdbscan"], "~60 min"),
    "clu_compare": ("Clustering baseline-vs-tuned table", ["src.clustering.compare"], "seconds"),
    "reg_tune": ("Tune all regression models", ["src.regression.tune"], "long"),
    "reg_compare": ("Regression comparison table", ["src.regression.compare"], "minutes"),
    "clf_baseline": ("Classification baselines", ["src.classification.baseline"], "minutes"),
    "clf_tune": ("Tune all classification models", ["src.classification.tune"], "long"),
    "clf_compare": ("Classification comparison table", ["src.classification.compare"], "minutes"),
    "dimred": ("PCA / LDA experiments", ["src.evaluation.dimred_experiment"], "minutes"),
    "tests": ("Run all tests", ["pytest", "-q", "tests"], "~1 min"),
}


def clear_caches() -> None:
    st.cache_data.clear()
    st.cache_resource.clear()
    from src.classification.predict import load_deployed
    from src.inference import clustering, regression
    load_deployed.cache_clear()
    regression.load_regression.cache_clear()
    clustering.load_clusterer.cache_clear()


def run(key: str) -> int:
    label, args, _ = COMMANDS[key]
    cmd = [sys.executable, "-m", *args]
    st.markdown(f"**Running:** `python -m {' '.join(args)}`")
    box, lines, t0 = st.empty(), [], time.time()
    with st.spinner(f"{label} ..."):
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            lines.append(line.rstrip())
            box.code("\n".join(lines[-30:]) or "...", language="text")
        code = proc.wait()
    took = time.time() - t0
    (st.success if code == 0 else st.error)(f"Finished with exit code {code} in {took:.0f} s.")
    clear_caches()
    return code


def status() -> pd.DataFrame:
    rows = []
    for label, path, key in ARTIFACTS:
        p = Path(path)
        rows.append({"artifact": label, "file": path, "ready": "yes" if p.exists() else "missing",
                     "size (MB)": round(p.stat().st_size / 1e6, 1) if p.exists() else None,
                     "saved": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M") if p.exists() else "",
                     "made by": f"python -m {' '.join(COMMANDS[key][1])}"})
    return pd.DataFrame(rows)


def render() -> None:
    floor_header("B", "Back office", "Train or load models", "Saved models and pipeline runs",
                 ["Loads saved artifacts", "Train missing models", "Run tuning", "Run clustering",
                  "No retraining at start-up"])
    raw = Path(data.config()["paths"]["raw_data"])
    if not raw.exists():
        st.error(f"`{raw}` is missing. Download H2.csv (see README) and save it there.")
    st.markdown("##### Saved artifacts")
    s = status()
    table(s)
    missing = s[(s["ready"] == "missing") & ~s["artifact"].str.contains("optional")]
    if len(missing):
        note("The app never trains on start-up: predictions load these files. Build a missing one below "
             "(the classification and regression builders refit the <b>frozen</b> model choice on its training "
             "data; the test set is not touched).", "seal")
        cols = st.columns(len(missing))
        for col, (_, r) in zip(cols, missing.iterrows()):
            key = next(k for lab, _, k in ARTIFACTS if lab == r["artifact"])
            if col.button(f"Build: {r['artifact']}", key=f"build_{key}", width="stretch"):
                st.session_state["bo_run"] = key
    else:
        note("All artifacts are ready. The other floors load them; nothing is retrained.")

    st.markdown("##### Run a pipeline step")
    a, b = st.columns([3, 1])
    key = a.selectbox("Step", list(COMMANDS), format_func=lambda k: f"{COMMANDS[k][0]}  ({COMMANDS[k][2]})",
                      key="bo_pick", label_visibility="collapsed")
    if b.button("Run", type="primary", width="stretch"):
        st.session_state["bo_run"] = key
    st.caption("Runs from the project folder with the same Python as the app. Long steps keep the page busy "
               "until they finish; the terminal works too (see README).")
    todo = st.session_state.pop("bo_run", None)
    if todo:
        run(todo)
