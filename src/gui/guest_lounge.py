"""5F · Guest lounge: clustering. Baseline vs tuned for 5 algorithms, the cluster-count
search, PCA maps, the dendrogram, interpretation cards, and running the analysis."""
from __future__ import annotations

import html

import altair as alt
import pandas as pd
import streamlit as st

from src.gui import data
from src.gui.style import (BLUE, CORAL, SAND, TEAL, before_after_chart, figure, floor_header, note, show_chart, table)
from src.features.feature_lists import get_feature_lists
from src.inference.clustering import segment_name

ALGOS = ["kmeans", "gmm", "agglomerative", "dbscan", "hdbscan"]
CARD_COLOURS = ["#3D7D7B", "#4E6F9E", "#8A6A3A", "#9A5A4A", "#6A5F8E", "#4F7A5A", "#5E7F8E", "#7A6A55",
                "#5B6670", "#8E6E7E", "#46707A", "#6E7A48", "#80624A", "#4A5E86", "#7A4E5E"]


def tournament(comp: pd.DataFrame) -> None:
    metric = st.segmented_control("Score", ["Silhouette", "Silhouette × coverage", "Davies–Bouldin",
                                            "Stability"], default="Silhouette", key="clu_metric") or "Silhouette"
    col, lower = {"Silhouette": ("silhouette", False), "Silhouette × coverage": ("silhouette_x_coverage", False),
                  "Davies–Bouldin": ("davies_bouldin", True), "Stability": ("stability_ari", False)}[metric]
    piv = comp.pivot_table(index="algorithm", columns="config", values=col).reset_index()
    piv["algorithm"] = piv["algorithm"].map(data.nice)
    show_chart(before_after_chart(piv, "algorithm", "baseline", "tuned", metric, lower,
                                  highlight="GMM"))
    st.caption("Silhouette: higher = tighter, better separated groups. Davies–Bouldin: lower is better. "
               "Stability: refit on 5 random 80% samples, 1.0 = the same groups come back. Density methods "
               "(DBSCAN, HDBSCAN) are ranked on silhouette × coverage so they cannot win by calling rows noise.")
    keep = ["algorithm", "config", "params", "n_clusters", "silhouette", "silhouette_x_coverage",
            "davies_bouldin", "calinski_harabasz", "noise_pct", "smallest_cluster_pct", "largest_cluster_pct",
            "stability_ari", "fit_seconds"]
    view = comp[[c for c in keep if c in comp.columns]].copy()
    view["algorithm"] = view["algorithm"].map(data.nice)
    table(view)


def k_search() -> None:
    ks = data.csv("clustering/k_search.csv")
    tuned = data.csv("clustering/kmeans_tuned_eval.csv")
    if ks is None:
        st.info("Run `python -m src.clustering.kmeans_baseline` first.")
        return
    long = ks.melt(id_vars="k", value_vars=["silhouette_train", "silhouette_val"], var_name="split",
                   value_name="silhouette")
    long["split"] = long["split"].str.replace("silhouette_", "")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("##### Silhouette by number of clusters")
        show_chart(alt.Chart(long).mark_line(point=True, strokeWidth=3).encode(
            x=alt.X("k:O", title="k"), y=alt.Y("silhouette:Q", scale=alt.Scale(zero=False)),
            color=alt.Color("split:N", scale=alt.Scale(range=[TEAL, SAND]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["k", "split", alt.Tooltip("silhouette:Q", format=".4f")]).properties(height=260))
    with b:
        st.markdown("##### Davies–Bouldin (lower is better) and smallest cluster")
        db = ks.melt(id_vars="k", value_vars=["davies_bouldin_train", "davies_bouldin_val"], var_name="split",
                     value_name="davies_bouldin")
        db["split"] = db["split"].str.replace("davies_bouldin_", "")
        show_chart(alt.Chart(db).mark_line(point=True, strokeWidth=3).encode(
            x=alt.X("k:O", title="k"), y=alt.Y("davies_bouldin:Q", scale=alt.Scale(zero=False)),
            color=alt.Color("split:N", scale=alt.Scale(range=[BLUE, CORAL]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["k", "split", alt.Tooltip("davies_bouldin:Q", format=".3f")]).properties(height=260))
    if tuned is not None:
        r = tuned.iloc[0]
        note(f"The tuned K-Means uses <b>{int(r['n_clusters'])} clusters</b> ({html.escape(str(r['params']))}): "
             "the most stable choice among the configurations within 0.02 of the best silhouette, with no cluster "
             f"under {data.config()['clustering']['min_cluster_pct']}% of bookings.")
    with st.expander("Saved figures"):
        figure("outputs/clustering/01_k_search.png")
        figure("outputs/clustering/05_gmm_bic.png", "GMM: BIC by number of components")


def guest_cards(algo: str) -> None:
    prof = data.csv(f"clustering/cluster_profiles_{algo}_tuned.csv")
    if prof is None:
        st.info(f"Run `python -m src.clustering.tune {algo}` to create the profiles.")
        return
    prof = prof.sort_values("size_pct", ascending=False)
    has = lambda c: c in prof.columns
    st.caption(f"{len(prof)} groups found by tuned {data.nice(algo)}, largest first. Names are written from "
               "each group's medians; cancel and returning shares are attached AFTER clustering (profile only).")
    cols = st.columns(4)
    for i, (cid, p) in enumerate(prof.iterrows()):
        name = "Noise (no group)" if int(cid) == -1 else segment_name(p)
        rarity = "COMMON" if p["size_pct"] >= 15 else "UNCOMMON" if p["size_pct"] >= 5 else "RARE"
        nights, guests = p["median_TotalNights"], p["median_TotalGuests"]
        lines = [f"lead {p['median_LeadTime']:.0f} days · {nights:.0f} night{'' if nights == 1 else 's'}",
                 f"{guests:.0f} guest{'' if guests == 1 else 's'} · €{p['median_ADR']:.0f}/night",
                 f"{html.escape(str(p['top_MarketSegment']))} · {html.escape(str(p['top_CustomerType']))}"]
        if has("cancel_rate_profile_only"):
            lines.append(f"<b>{p['cancel_rate_profile_only']:.0%}</b> cancelled")
        if has("returning_share_profile_only"):
            lines.append(f"{p['returning_share_profile_only']:.1%} returning guests")
        colour = CARD_COLOURS[i % len(CARD_COLOURS)]
        cols[i % 4].markdown(
            f'<div class="guest-card"><div class="top" style="background:{colour}"><span>{rarity} · #{int(cid)}</span>'
            f'<span>{p["size_pct"]:.1f}%</span></div><div class="body"><strong>{html.escape(name)}</strong>'
            + "<br>".join(lines) + "</div></div>", unsafe_allow_html=True)
        if i % 4 == 3:
            st.markdown("")


def render() -> None:
    floor_header("5F", "Guest lounge", "Clustering", "What kinds of guests does the hotel have?",
                 ["5 algorithms", "Baseline vs tuned", "Silhouette · Davies–Bouldin", "Cluster-count search",
                  "PCA 2-D map", "Dendrogram", "Interpretation", "No target used"])
    comp = data.csv("clustering/comparison.csv")
    if comp is None:
        st.info("Run the clustering scripts, then `python -m src.clustering.compare` (see the Back office).")
        return
    dims = int(comp["space_dims"].iloc[0]) if "space_dims" in comp.columns else None
    fl = get_feature_lists("clustering")
    used = fl["numeric"] + fl["categorical"]
    note("Clustering space: <b>" + ", ".join(used) + "</b>"
         + (f" → {dims} dimensions" if dims else "") + ". Numbers are power-transformed, categories one-hot "
         "encoded and weighted so each block carries half of the distance. IsCanceled is never an input.")
    tabs = st.tabs(["Tournament", "How many clusters?", "PCA maps", "Dendrogram", "Guest cards"])
    with tabs[0]:
        tournament(comp)
    with tabs[1]:
        k_search()
    with tabs[2]:
        algo = st.segmented_control("Algorithm", ALGOS, default="gmm", format_func=data.nice, key="clu_map") or "gmm"
        figure(f"outputs/clustering/{algo}_tuned_pca.png", f"Tuned {data.nice(algo)} in the first two principal components")
        with st.expander("Baseline maps and extra views"):
            for f, cap in (("02_pca_clusters.png", "K-Means baseline"), ("03_gmm_pca_clusters.png", "GMM baseline"),
                           ("04_gmm_confidence.png", "GMM membership confidence"),
                           ("08_dbscan_pca_clusters.png", "DBSCAN baseline"), ("07_dbscan_k_distance.png", "DBSCAN k-distance knee"),
                           ("12_hdbscan_pca_clusters.png", "HDBSCAN baseline"), ("13_hdbscan_membership.png", "HDBSCAN membership")):
                figure(f"outputs/clustering/{f}", cap)
    with tabs[3]:
        figure("outputs/clustering/10_agglomerative_dendrogram.png", "Ward dendrogram")
        note("Full agglomerative clustering on ~47,000 rows needs O(n²) memory, so the hierarchy is built on a "
             "fixed 5,000-row sample and every other booking joins its nearest cluster centre.")
        figure("outputs/clustering/11_agglomerative_pca_clusters.png", "Agglomerative baseline in PCA space")
    with tabs[4]:
        algo = st.segmented_control("Algorithm", ALGOS, default="gmm", format_func=data.nice, key="clu_cards") or "gmm"
        guest_cards(algo)
    with st.expander("Clustering report"):
        st.markdown(data.text("reports/Clustering.md") or "reports/Clustering.md not found")
