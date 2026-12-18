"""7F · Detective room: the leakage audit. Prediction point, when each column becomes
known, the evidence, per-task risks and how the workflow keeps steps apart."""
from __future__ import annotations

import html

import altair as alt
import pandas as pd
import streamlit as st

from src.features.feature_lists import COLUMN_DECISIONS, PREDICTION_POINT, get_feature_lists
from src.gui import data
from src.gui.style import floor_header, note, show_chart, table

CORAL, SAND, SAGE, TEAL = "#C8102E", "#B7791F", "#1F7A55", "#2B6CB0"   # inks that read on paper
TIER_COLOUR = {"safe": SAGE, "uncertain": SAND, "leak": CORAL, "target": TEAL, "dropped": "#8A8F94"}
# When a value becomes final in a booking's life. Columns not listed are known at booking.
LATER = {"TotalOfSpecialRequests": 2, "BookingChanges": 2, "Country": 3, "AssignedRoomType": 3,
         "RequiredCarParkingSpaces": 3, "ReservationStatus": 4, "ReservationStatusDate": 4, "IsCanceled": 4}
STAGES = ["Booking made", "Confirmation", "Before arrival", "Check-in", "Checkout or cancel"]


CASES = {
    "Regression (ADR)": [
        ("Banned", CORAL, "The 5 leak columns", "Written at check-in or later, so a price model at confirmation cannot see them."),
        ("Banned", CORAL, "IsCanceled", "A future outcome: never an input for ADR."),
        ("Kept, explained", SAGE, "ArrivalDateYear", "Known at booking; prices rise every year, so it is used for ADR only."),
        ("Rule", TEAL, "Nothing built from ADR", "No feature is derived from the target; all scaling is fit on train folds."),
    ],
    "Classification (IsCanceled)": [
        ("Banned", CORAL, "ReservationStatus (+ date)", "It is the answer itself (Canceled / Check-Out), and its date comes after it."),
        ("Banned", CORAL, "AssignedRoomType, BookingChanges, parking", "Only final at check-in or later; parking > 0 never cancels."),
        ("Watched", SAND, "Country, TotalOfSpecialRequests", "May change after booking: kept, and removed in a strict ablation to measure the gap."),
        ("Kept, explained", SAGE, "DepositType = Non Refund", "Agreed at booking. It cancels almost always: a data quirk, not a timing leak."),
    ],
    "Clustering": [
        ("No target", SAGE, "IsCanceled", "Never an input: only attached afterwards to describe the groups."),
        ("Left out", CORAL, "DepositType", "Non Refund would create a 'will cancel' group, a grouping that depends on the answer."),
        ("Profile only", SAND, "IsReturning", "Shown per group as a share, not used to build the groups."),
        ("Rule", TEAL, "Tuned without labels", "Chosen by silhouette and stability, never by cancel rate."),
    ],
}


def timeline() -> None:
    stage_cols = {i: [] for i in range(len(STAGES))}
    for col, (tier, _) in COLUMN_DECISIONS.items():
        if tier in ("leak", "uncertain") or col in LATER:
            stage_cols[LATER.get(col, 0)].append(f"{col} (uncertain)" if tier == "uncertain" else col)
    audit = data.csv("features/column_audit.csv")
    tiers = audit.set_index("column")["tier"] if audit is not None else pd.Series(
        {c: t for c, (t, _) in COLUMN_DECISIONS.items()})
    n_safe = int((tiers == "safe").sum())
    stage_cols[0] = ["LeadTime", "DepositType", "MarketSegment", "Agent", f"... {n_safe} safe columns",
                     "ADR (target for regression; input for classification and clustering)"]
    stage_cols[1] = ["all three models run here"]
    colour = {0: SAGE, 1: TEAL, 2: SAND, 3: CORAL, 4: CORAL}
    verdict = {0: "safe", 1: "prediction point", 2: "uncertain / leak", 3: "leak", 4: "leak / answer"}
    cells = "".join(
        f'<div class="stage"><div class="dot" style="background:{colour[i]};box-shadow:0 0 0 2px {colour[i]}"></div>'
        f'<strong>{s}</strong><span class="badge" style="background:{colour[i]}">{verdict[i]}</span><br>'
        f'<span style="font-family:monospace;font-size:.75rem">{html.escape(", ".join(stage_cols[i]))}</span></div>'
        for i, s in enumerate(STAGES))
    st.markdown(f'<div class="timeline">{cells}</div>', unsafe_allow_html=True)


def render() -> None:
    floor_header("7F", "Detective room", "Leakage audit", "Which columns are allowed to know the answer?",
                 ["Prediction point", "Leakage risks per task", "Why each feature is OK", "Evidence",
                  "Train-only fitting"])
    note(f"<b>Prediction point.</b> {html.escape(PREDICTION_POINT)}")
    st.markdown("##### Timeline of one booking · when does each column become known?")
    timeline()

    st.markdown("##### Case files")
    tabs = st.tabs(list(CASES))
    for tab, (task, notes) in zip(tabs, CASES.items()):
        with tab:
            cols = st.columns(len(notes))
            for k, (col, (verdict, colour, head, body)) in enumerate(zip(cols, notes)):
                paper = ["#FFF59D", "#FFD6E0", "#D7E6FF", "#C9F2E1"][k % 4]
                tilt = ["-1.5deg", "1deg", "-0.5deg", "1.5deg"][k % 4]
                col.markdown(
                    f'<div class="sticky" style="background:{paper};transform:rotate({tilt})"><span class="pin"></span>'
                    f'<div style="font-size:11px;font-weight:700;letter-spacing:.08em;color:{colour}">{verdict.upper()}</div>'
                    f'<div style="font:700 15px \'Space Grotesk\',sans-serif;margin:4px 0 6px">{html.escape(head)}</div>'
                    f'{html.escape(body)}</div>', unsafe_allow_html=True)

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("##### Column audit · all 31 source columns")
        audit = data.csv("features/column_audit.csv")
        if audit is None:
            audit = pd.DataFrame([{"column": c, "tier": t, "reason": r} for c, (t, r) in COLUMN_DECISIONS.items()])
        tiers = st.multiselect("Show tiers", sorted(audit["tier"].unique()), default=sorted(audit["tier"].unique()),
                               key="leak_tiers")
        table(audit[audit["tier"].isin(tiers)], height=420)
    with right:
        st.markdown("##### Evidence (train split only)")
        ev = data.csv("features/leakage_evidence.csv")
        if ev is not None:
            long = ev.melt(id_vars="check", value_vars=["cancel_rate_in_group", "cancel_rate_rest"],
                           var_name="group", value_name="cancel rate")
            long["group"] = long["group"].map({"cancel_rate_in_group": "in group", "cancel_rate_rest": "rest"})
            show_chart(alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
                y=alt.Y("check:N", title=None, axis=alt.Axis(labelLimit=220)), yOffset="group:N",
                x=alt.X("cancel rate:Q", axis=alt.Axis(format="%")),
                color=alt.Color("group:N", scale=alt.Scale(range=[CORAL, "#C9C3B8"]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["check", "group", alt.Tooltip("cancel rate:Q", format=".1%")]).properties(height=330))
        st.markdown("##### Features per task")
        rows = []
        for task in ("regression", "classification", "clustering"):
            fl = get_feature_lists(task)
            rows.append({"task": task, "target": fl["target"] or "none",
                         "inputs": len(fl["numeric"]) + len(fl["categorical"])})
        table(pd.DataFrame(rows))
        note("Separation: split first (test locked) → every encoder, scaler, PCA / LDA is fitted inside the "
             "pipeline on training folds → tuning uses CV on train → the chosen model is frozen → each track was "
             "scored once on the test set. Test scores were never used to choose a model.",
             "seal")
    with st.expander("Prediction point report"):
        st.markdown(data.text("reports/PredictionPoint.md") or "reports/PredictionPoint.md not found")
