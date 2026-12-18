"""1F · Data vault: dataset information, data quality, EDA figures, split and pipelines."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.gui import data
from src.gui.style import (BLUE, CORAL, SAND, TEAL, card, figure, floor_header, note, show_chart, table)

EDA_FIGURES = [
    ("01_missing_values.png", "Missing values"), ("02_class_balance.png", "Class balance"),
    ("03_adr_distribution.png", "ADR distribution"), ("04_numeric_distributions.png", "Numeric distributions"),
    ("05_cancel_by_month.png", "Cancel rate by month"), ("06_cancel_by_deposit.png", "Cancel rate by deposit"),
    ("07_cancel_by_segment.png", "Cancel rate by segment"), ("08_adr_by_month.png", "ADR by month"),
    ("09_adr_by_category.png", "ADR by category"), ("10_correlation_heatmap.png", "Correlations"),
    ("11_cardinality.png", "Category cardinality"),
]


def render() -> None:
    floor_header("1F", "Data vault", "Data and preprocessing", "What is in H2.csv, and how is it cleaned?",
                 ["Size and types", "Missing values", "Duplicates", "Unusual values", "Skew and outliers",
                  "Split strategy", "Pipelines"])
    overview = data.csv("eda/column_overview.csv", index_col=0)
    quality = data.csv("eda/data_quality_checks.csv", index_col=0)
    split = data.csv("split/split_summary.csv")
    if overview is None:
        st.info("Run `python -m src.data.eda` to create the data tables.")
        return
    q = quality["value"].to_dict() if quality is not None else {}

    c = st.columns(4)
    with c[0]:
        card("Bookings", f"{int(q.get('rows_full', 79330)):,}", "rows in H2.csv (City Hotel)")
    with c[1]:
        card("Columns", f"{len(overview)}", "source variables", tone="info")
    dup_key = next((k for k in q if "dup" in k.lower()), None)
    with c[2]:
        shared = int(q.get("val_rows_identical_to_a_train_row", 0)) + int(q.get("test_rows_identical_to_a_train_row", 0))
        card("Duplicate rows", f"{int(q[dup_key]):,}" if dup_key else "see table",
             f"{shared} shared between train and val/test", tone="mid")
    with c[3]:
        rate = split.set_index("split").loc["train", "cancel_rate"] if split is not None else None
        card("Cancelled", f"{rate:.1%}" if rate is not None else "-", "IsCanceled = 1 (train)", tone="risk")

    st.markdown("")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("##### Missing values")
        miss = overview[overview["n_missing"] > 0].reset_index().rename(columns={"index": "column"})
        miss = miss.sort_values("pct_missing", ascending=False)
        if len(miss):
            show_chart(alt.Chart(miss).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
                x=alt.X("pct_missing:Q", title="% missing"), y=alt.Y("column:N", sort="-x", title=None),
                tooltip=["column", "n_missing", alt.Tooltip("pct_missing:Q", format=".2f")])
                .properties(height=40 * len(miss) + 20))
        note("Company (mostly missing) becomes a <b>HasCompany</b> flag and Agent a <b>HasAgent</b> flag; "
             "Children is filled with 0. All filling happens inside the fitted pipelines.")
        st.markdown("##### Data quality checks")
        if quality is not None:
            qq = quality.reset_index()
            qq.columns = ["check", "value"]
            table(qq, height=300)
    with right:
        st.markdown("##### Train / validation / test split")
        if split is not None:
            colours = {"train": TEAL, "val": SAND, "test": CORAL}
            parts = "".join(
                f'<div style="flex:{r.rows};background:{colours.get(r.split, BLUE)};color:#170F38;padding:10px 12px;'
                f'font-size:.85rem;font-weight:600;white-space:nowrap;overflow:hidden">{r.split} · {r.rows:,} · '
                f'{r.cancel_rate:.1%} cancel</div>'
                for r in split.set_index("split").loc[["train", "val", "test"]].reset_index().itertuples())
            st.markdown(f'<div style="display:flex;border-radius:10px;overflow:hidden;margin:4px 0 12px">{parts}</div>',
                        unsafe_allow_html=True)
            note("Stratified by IsCanceled (same cancel rate in every part). Models are tuned with "
                 "5-fold cross-validation on <b>train</b>. Each track was scored once on the <b>test</b> set. "
                 "Test scores were never used to choose a model.",
                 "seal")
        st.markdown("##### Pipeline (fit on train only)")
        steps = pd.DataFrame({
            "step": ["1 Load", "2 Clean", "3 Engineer", "4 Leak filter", "5 Encode + scale", "6 Model"],
            "what happens": ["H2.csv, 'NULL' to missing, source labels kept",
                             "remove impossible rows (no guests, ADR out of range)",
                             "TotalNights, TotalGuests, HasAgent, HasCompany, ArrivalDayOfWeek",
                             "drop columns known only after confirmation (see 7F)",
                             "impute, one-hot, scale: fitted inside each sklearn Pipeline",
                             "one saved pipeline per task in artifacts/"]})
        table(steps)
        num = data.csv("eda/numeric_summary.csv", index_col=0)
        if num is not None:
            with st.expander("Numeric summary (train)"):
                st.dataframe(num.round(2), width="stretch")
        cat = data.csv("eda/categorical_summary.csv", index_col=0)
        if cat is not None:
            with st.expander("Categorical summary (train)"):
                st.dataframe(cat, width="stretch")

    st.markdown("##### Exploratory plots")
    tabs = st.tabs([t for _, t in EDA_FIGURES])
    for tab, (f, t) in zip(tabs, EDA_FIGURES):
        with tab:
            figure(f"outputs/eda/{f}", t)
    with st.expander("Data understanding report"):
        st.markdown(data.text("reports/Data_Understanding.md") or "reports/Data_Understanding.md not found")
