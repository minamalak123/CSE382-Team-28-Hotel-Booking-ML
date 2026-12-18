"""Cached readers for the result files the pipeline scripts write. A missing file returns
None (the page then says which script creates it) instead of crashing the app."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

OUT = Path("outputs")
ART = Path("artifacts")


def _stamp(path: Path) -> float:
    """File time, passed to the cached readers so a re-run shows up without a restart."""
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _csv(path: str, stamp: float, index_col=None):
    return pd.read_csv(path, index_col=index_col)


@st.cache_data(show_spinner=False)
def _json(path: str, stamp: float):
    return json.loads(Path(path).read_text())


def csv(rel: str, index_col=None) -> pd.DataFrame | None:
    path = OUT / rel
    return _csv(str(path), _stamp(path), index_col) if path.exists() else None


def jsn(rel: str, root: Path = OUT) -> dict | None:
    path = root / rel
    return _json(str(path), _stamp(path)) if path.exists() else None


@st.cache_data(show_spinner=False)
def config() -> dict:
    return yaml.safe_load(Path("config.yaml").read_text())


def text(rel: str) -> str | None:
    path = Path(rel)
    return path.read_text(encoding="utf-8") if path.exists() else None


def nice(name: str) -> str:
    """logistic_regression -> Logistic regression"""
    special = {"xgboost": "XGBoost", "knn": "KNN", "mlp": "MLP (neural net)", "gmm": "GMM",
               "dbscan": "DBSCAN", "hdbscan": "HDBSCAN", "kmeans": "K-Means"}
    return special.get(name, str(name).replace("_", " ").capitalize())
