"""4F · Shrink lab: PCA and LDA. Explained variance, the number of components kept,
supervised models with vs without PCA, and original vs PCA vs LDA features."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.gui import data
from src.gui.style import BLUE, CORAL, SAND, TEAL, card, figure, floor_header, note, show_chart, table

FEATURE_COLOURS = alt.Scale(domain=["none", "pca", "lda"], range=[TEAL, SAND, BLUE])


def variance_chart(v: pd.DataFrame, target: float = 0.95) -> tuple[alt.Chart, int]:
    k = int(v.loc[v["cumulative"] >= target, "component"].min())
    base = alt.Chart(v).encode(x=alt.X("component:Q", title="number of principal components",
                                       scale=alt.Scale(domain=[1, int(v["component"].max())], nice=False)))
    line = base.mark_line(color=TEAL, strokeWidth=3).encode(
        y=alt.Y("cumulative:Q", title="variance kept", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        tooltip=["component", alt.Tooltip("cumulative:Q", format=".1%")])
    rule = alt.Chart(pd.DataFrame({"y": [target]})).mark_rule(color=SAND, strokeDash=[6, 4]).encode(y="y:Q")
    pick = alt.Chart(pd.DataFrame({"component": [k], "cumulative": [float(v.loc[v.component == k, "cumulative"].iloc[0])]})
                     ).mark_point(size=220, color=CORAL, filled=True).encode(x="component:Q", y="cumulative:Q")
    return (line + rule + pick).properties(height=280), k


def feature_bars(df: pd.DataFrame, metric: str, title: str, colours: alt.Scale = FEATURE_COLOURS) -> alt.Chart:
    """Dot plot (not bars from zero) so small differences between feature sets are visible."""
    d = df.copy()
    d["model"] = d["model"].map(data.nice)
    return alt.Chart(d).mark_circle(size=200, opacity=1).encode(
        y=alt.Y("model:N", title=None), x=alt.X(f"{metric}:Q", title=title, scale=alt.Scale(zero=False)),
        color=alt.Color("features:N", scale=colours, legend=alt.Legend(orient="top", title="inputs")),
        tooltip=["model", "features", "n_model_inputs", alt.Tooltip(f"{metric}:Q", format=".4f")]
    ).properties(height=50 * d["model"].nunique() + 40)


def regression() -> None:
    """Regression uses its own PCA run on paid bookings (ADR > 0), the data the final regression work uses."""
    v = data.csv("regression/pca/pca_variance.csv")
    comp = data.csv("regression/pca/pca_comparison.csv")
    if v is None or comp is None:
        st.info("Run `python -m src.regression.pca` to create the regression PCA tables.")
        return
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("##### Cumulative explained variance · regression inputs (paid bookings)")
        chart, k = variance_chart(v)
        show_chart(chart)
    kept = float(v.loc[v["component"] == k, "cumulative"].iloc[0])
    with right:
        card("Components kept", f"{k} of {len(v)}", f"{kept:.2%} of the variance (target 95%)", tone="mid")
        st.markdown("")
        note("Rule: keep the smallest number of components that explains at least 95% of the variance "
             "of the prepared (encoded and scaled) inputs. PCA is fitted inside each pipeline on training "
             "rows only. Scores use paid bookings only (ADR above 0).")
    st.markdown("##### With vs without PCA · validation RMSE (€)")
    show_chart(feature_bars(comp, "val_RMSE", "validation RMSE in € (lower is better)",
                            alt.Scale(domain=["none", "pca"], range=[TEAL, SAND])))
    note("PCA made every regression model worse, so we did not use it.", "seal")
    table(comp.round(4))
    figure("outputs/regression/pca/pca_variance.png", "Saved figure (paid bookings)")
    with st.expander("Older shared experiment, includes free nights"):
        old = data.csv("dimred/dimred_comparison_regression.csv")
        if old is not None:
            st.caption("Run by src.evaluation.dimred_experiment on all bookings, ADR = 0 included. "
                       "Not comparable with the Price arena scores.")
            table(old.round(4))


def render() -> None:
    floor_header("4F", "Shrink lab", "PCA and LDA", "Can fewer inputs do the same job?",
                 ["Explained variance", "Components justified", "2+ models with vs without PCA",
                  "Original vs PCA vs LDA", "Fitted inside the pipeline"])
    task = st.segmented_control("Feature space", ["classification", "regression", "clustering"],
                                default="classification", key="dimred_task") or "classification"
    if task == "regression":
        regression()
        return
    v = data.csv(f"dimred/pca_variance_{task}.csv")
    comp = data.csv(f"dimred/dimred_comparison_{task}.csv")
    if v is None:
        st.info("Run `python -m src.evaluation.dimred_experiment` to create the PCA tables.")
        return
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(f"##### Cumulative explained variance · {task} inputs")
        chart, k = variance_chart(v)
        show_chart(chart)
    with right:
        card("Components kept", f"{k} of {len(v)}", "fewest components holding 95% of the variance", tone="mid")
        st.markdown("")
        note("Rule: keep the smallest number of components that explains at least 95% of the variance "
             "of the prepared (encoded and scaled) inputs. PCA and LDA are fitted inside each pipeline, on "
             "training folds only, so they never see validation or test rows.")

    if comp is None:
        return
    if task == "classification":
        st.markdown("##### Original vs PCA vs LDA · validation F1")
        show_chart(feature_bars(comp, "val_f1", "validation F1 (higher is better)"))
        lr = comp[comp["model"] == "logistic_regression"].set_index("features")
        if {"none", "pca", "lda"} <= set(lr.index):
            st.caption(f"Logistic regression: {int(lr.loc['none','n_model_inputs'])} inputs → F1 "
                       f"{lr.loc['none','val_f1']:.3f}; PCA {int(lr.loc['pca','n_model_inputs'])} → "
                       f"{lr.loc['pca','val_f1']:.3f}; LDA {int(lr.loc['lda','n_model_inputs'])} → "
                       f"{lr.loc['lda','val_f1']:.3f}.")
    else:
        st.markdown("##### Clustering in the full space vs PCA spaces")
        note("Clustering is scored in its own space and in the full space (silhouette_full) so the "
             "comparison is fair; ari_vs_none shows how much the groups change.")
    table(comp.round(4))
    figure(f"outputs/dimred/pca_variance_{task}.png", "Saved figure")
