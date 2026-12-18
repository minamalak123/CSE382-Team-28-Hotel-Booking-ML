"""Which guest segment does a booking belong to? Uses a saved, tuned clustering pipeline
(preprocessor + model) written by `python -m src.clustering.tune <algorithm>`.

Only algorithms that can place a NEW booking are offered: GMM (with a membership
probability) and K-Means. DBSCAN / HDBSCAN have no predict step and the agglomerative
"extender" only copies its sample's labels, so they are shown as analysis, not used here.

Segment names are written from each cluster's own profile (outputs/clustering/
cluster_profiles_<algorithm>_tuned.csv), so they stay correct after a re-run.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.inference.booking import task_input

ART_DIR = Path("artifacts")
OUT_DIR = Path("outputs/clustering")
DEPLOYABLE = ("gmm", "kmeans")          # first one found is the default

WHO = {"Groups": "Group bookers", "Online TA": "Online bookers",
       "Offline TA/TO": "Agency bookers", "Direct": "Direct bookers",
       "Corporate": "Corporate guests", "Complementary": "Complimentary stays",
       "Aviation": "Airline crew"}


def artifact_path(name: str) -> Path:
    return ART_DIR / f"{name}_tuned.joblib"


def available() -> list[str]:
    return [n for n in DEPLOYABLE if artifact_path(n).exists()]


@lru_cache(maxsize=4)
def load_clusterer(name: str):
    path = artifact_path(name)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Create it with: python -m src.clustering.tune {name}")
    return joblib.load(path)


def profiles(name: str) -> pd.DataFrame:
    path = OUT_DIR / f"cluster_profiles_{name}_tuned.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.clustering.tune {name}")
    return pd.read_csv(path, index_col="cluster")


def segment_name(p: pd.Series) -> str:
    """A short, readable name built only from the cluster's medians and top categories."""
    who = WHO.get(p.get("top_MarketSegment"), f"{p.get('top_MarketSegment')} bookers")
    traits = []
    lead, adr = p.get("median_LeadTime", np.nan), p.get("median_ADR", np.nan)
    guests, req = p.get("median_TotalGuests", np.nan), p.get("median_TotalOfSpecialRequests", 0)
    if lead >= 150:
        traits.append("book far ahead")
    elif lead <= 21:
        traits.append("last-minute")
    if adr >= 130:
        traits.append("premium rate")
    elif adr <= 80:
        traits.append("low rate")
    if guests >= 3:
        traits.append("parties")
    elif guests <= 1:
        traits.append("solo")
    if req >= 1:
        traits.append("with requests")
    customer = p.get("top_CustomerType")
    if customer in ("Contract", "Group", "Transient-Party"):
        traits.append(customer.lower())
    return who + (" · " + ", ".join(traits[:3]) if traits else "")


def assign_segment(booking: dict, name: str | None = None) -> dict:
    """Cluster id, its readable name, its profile row and (GMM only) the probability
    that the booking belongs to it."""
    name = name or (available() or [DEPLOYABLE[0]])[0]
    pipe = load_clusterer(name)
    X = task_input(booking, "clustering")
    cluster = int(pipe.predict(X)[0])
    prob = float(pipe.predict_proba(X)[0].max()) if hasattr(pipe[-1], "predict_proba") else None
    prof = profiles(name)
    row = prof.loc[cluster] if cluster in prof.index else pd.Series(dtype=object)
    return {"algorithm": name, "cluster": cluster, "probability": prob,
            "name": segment_name(row) if len(row) else f"Segment {cluster}",
            "profile": row.to_dict()}
