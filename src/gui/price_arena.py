"""2F · Price arena: regression (ADR). Baseline vs tuned for every model, CV and
validation, the selection rule, and the one-time test results."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.gui import data
from src.gui.style import (SAND, before_after_chart, card, floor_header, note, show_chart, table)

def finalists(frozen: dict, gap: dict, test, gap_test) -> None:
    """Main choice vs the gap-limited choice (added after TA feedback), side by side."""
    st.markdown("##### Two finalists: best accuracy vs limited overfitting")
    rows = []
    for label, f, t in (("Main choice (lowest CV RMSE)", frozen, test), ("Gap-limited choice (gap ≤ 5 pts)", gap, gap_test)):
        sel = t[t["selected"].astype(str) == "True"] if t is not None else None
        tr = sel.iloc[0] if sel is not None and len(sel) else None
        rows.append((label, f, tr))
    cols = st.columns(2)
    for col, (label, f, tr) in zip(cols, rows):
        with col:
            test_txt = (f"test RMSE €{tr['test_RMSE']:.2f} · MAE €{tr['test_MAE']:.2f} · R² {tr['test_R2']:.3f}"
                        if tr is not None else "test not scored yet")
            card(label, data.nice(f["selected_model"]),
                 f"CV RMSE €{f['cv_RMSE_mean']:.2f} · CV R² {f['cv_R2_mean']:.3f} · "
                 f"train-CV gap {f['r2_gap_percentage_points']:.1f} pts",
                 test_txt, tone="info" if "Main" in label else "mid")
    st.caption("Gap = train R² minus CV R² (percentage points): how much better a model does on data it was "
               "trained on. The gap-limited choice trades some accuracy for a model that overfits less. "
               "The app uses the main choice; the Rate clerk also shows the gap-limited price when that model is built.")


def gap_chart(summ: dict, limit: float) -> alt.Chart:
    rows = []
    for m, r in summ.items():
        rows.append({"model": data.nice(m), "config": "best (unrestricted)", "gap": r["r2_gap_percentage_points"]})
        if r.get("best_constrained"):
            rows.append({"model": data.nice(m), "config": "gap-limited", "gap": r["best_constrained"]["r2_gap_percentage_points"]})
    d = pd.DataFrame(rows)
    bars = alt.Chart(d).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("model:N", title=None), yOffset="config:N",
        x=alt.X("gap:Q", title="train R² − CV R² (percentage points, lower = less overfitting)"),
        color=alt.Color("config:N", scale=alt.Scale(range=["#FF8FB0", "#3DDC97"]), legend=alt.Legend(orient="top", title=None)),
        tooltip=["model", "config", alt.Tooltip("gap:Q", format=".2f")])
    rule = alt.Chart(pd.DataFrame({"x": [limit]})).mark_rule(color=SAND, strokeDash=[6, 4], strokeWidth=2).encode(x="x:Q")
    return (bars + rule).properties(height=60 * d["model"].nunique() + 30)


def future_year() -> None:
    """Temporal stress test: fit on 2015-2016 of the training split, score its 2017 bookings."""
    d = data.csv("regression/ablations/temporal_year_stress.csv")
    if d is None:
        return
    d = d[d["year_in_features"].astype(str) == "True"]
    if d.empty:
        return
    st.markdown("##### Can it predict a future year?")
    naive = float(d["naive_RMSE"].iloc[0])
    view = pd.DataFrame({"model": d["model"].map(data.nice), "CV RMSE": d["random_cv_RMSE"],
                         "2017 RMSE": d["RMSE"], "2017 bias (€)": d["bias"]}).round(2)
    table(view)
    worse = [data.nice(m) for m, r in zip(d["model"], d["RMSE"]) if r >= naive]
    beat = ("every model beats it" if not worse
            else f"{', '.join(worse)} {'does' if len(worse) == 1 else 'do'} worse than it")
    st.caption(f"The models were trained on 2015-2016 bookings and scored on 2017 bookings, all from the training "
               f"split. Their settings were tuned on data that included 2017. Always guessing the old average "
               f"gives an RMSE of {naive:.2f}; {beat}. A negative bias means 2017 prices are under-predicted.")


METRICS = {"RMSE": ("cv_RMSE_mean", True), "MAE": ("cv_MAE_mean", True), "R²": ("cv_R2_mean", False)}


def render() -> None:
    floor_header("2F", "Price arena", "Regression (ADR)", "Which model guesses the nightly rate best?",
                 ["5 models", "Baseline vs tuned", "MAE · MSE · RMSE · R²", "Cross-validation",
                  "Selection rule", "Overfitting gap", "Final test set", "Training time"])
    comp = data.csv("regression/comparison_val.csv")
    frozen = data.jsn("regression/selection_frozen.json")
    test = data.csv("regression/test_results.csv")
    gap = data.jsn("regression/selection_gap_frozen.json")
    gap_test = data.csv("regression/test_results_gap_limited.csv")
    summ = data.jsn("regression/tuning/tuning_summary.json")
    if comp is None:
        st.info("Run `python -m src.regression.compare` to create the comparison table.")
        return
    chosen = frozen["selected_model"] if frozen else None
    integ = data.csv("regression/diagnostics/split_integrity.csv")
    if integ is not None:
        note(f"Scores use paid bookings only (ADR above 0). {int(integ['zero_adr_rows_removed'].sum()):,} "
             "free-night bookings were removed after the split.")

    c = st.columns(4)
    if frozen:
        with c[0]:
            card("Deployed model", data.nice(chosen), "tuned · selected by CV, never by test", tone="info")
        with c[1]:
            card("CV RMSE", f"€{frozen['cv_RMSE_mean']:.2f}", f"± {frozen['cv_RMSE_se']:.2f} (1 SE), 5 folds")
        with c[2]:
            card("CV R²", f"{frozen['cv_R2_mean']:.3f}", f"MAE €{frozen['cv_MAE_mean']:.2f}")
    if test is not None and chosen:
        row = test[(test["model"] == chosen) & (test["selected"].astype(str) == "True")]
        if len(row):
            r = row.iloc[0]
            with c[3]:
                card("Final test", f"€{r['test_RMSE']:.2f}",
                     f"RMSE · MAE €{r['test_MAE']:.2f} · R² {r['test_R2']:.3f}", tone="mid")

    if frozen and gap:
        st.markdown("")
        finalists(frozen, gap, test, gap_test)
        if summ:
            st.markdown(f"##### Overfitting gap per model · limit {gap['max_gap_points']:g} points")
            show_chart(gap_chart(summ, gap["max_gap_points"]))

    st.markdown("")
    metric = st.segmented_control("Score by", list(METRICS), default="RMSE", key="reg_metric") or "RMSE"
    col, lower = METRICS[metric]
    base = comp[comp["kind"] == "default"].set_index("model")[col]
    tuned = comp[comp["kind"] == "tuned_unrestricted"].set_index("model")[col]
    pair = base.to_frame("baseline").join(tuned.to_frame("tuned"), how="inner").reset_index()
    pair["model"] = pair["model"].map(data.nice)
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(f"##### Before vs after tuning · mean 5-fold CV {metric}")
        show_chart(before_after_chart(pair, "model", "baseline", "tuned", f"CV {metric}", lower,
                                      highlight=data.nice(chosen) if chosen else None))
        refs = comp[comp["kind"] == "reference"].set_index("model")
        if len(refs):
            txt = " · ".join(f"{data.nice(m)}: {r[col]:.3f}" for m, r in refs.iterrows())
            st.caption(f"Reference lines (CV {metric}): {txt}. The diamond marks the deployed model.")
    with right:
        st.markdown("##### Selection rule")
        if frozen:
            note(frozen["rule"][:1].upper() + frozen["rule"][1:])
            st.caption(f"Cut-off: CV RMSE ≤ {frozen['one_se_cutoff']:.2f} · models inside: "
                       + ", ".join(data.nice(m) for m in frozen["models_within_one_se"]))
        speed = comp[comp["kind"] == "tuned_unrestricted"][["model", "cv_fit_seconds"]].copy()
        speed["model"] = speed["model"].map(data.nice)
        st.markdown("##### Training time (tuned, per CV fold)")
        show_chart(alt.Chart(speed).mark_bar(color=SAND, cornerRadiusEnd=4).encode(
            x=alt.X("cv_fit_seconds:Q", title="seconds"), y=alt.Y("model:N", sort="-x", title=None),
            tooltip=["model", alt.Tooltip("cv_fit_seconds:Q", format=".2f")]).properties(height=190))

    st.markdown("##### Full comparison: cross-validation and validation")
    cols = ["kind", "model", "cv_RMSE_mean", "cv_RMSE_se", "cv_MAE_mean", "cv_R2_mean", "val_MAE", "val_MSE",
            "val_RMSE", "val_R2", "r2_gap_percentage_points", "cv_fit_seconds"]
    view = comp[[c for c in cols if c in comp.columns]].copy()
    view["model"] = view["model"].map(data.nice)
    table(view.round(3))

    st.markdown("##### Final test set · every model, on unseen bookings")
    st.caption("Each track was scored once on the test set. Test scores were never used to choose a model.")
    which = "Main choice"
    if gap_test is not None:
        which = st.segmented_control("Test results of", ["Main choice", "Gap-limited choice"],
                                     default="Main choice", key="reg_test_which") or "Main choice"
        if which == "Gap-limited choice":
            test = gap_test
    if test is not None:
        t = test.copy()
        t["model"] = t["model"].map(data.nice)
        table(t.round(3), highlight="selected")
    else:
        note("Not run yet: <code>python -m src.regression.final_eval</code> (after the freeze).", "seal")

    future_year()

    with st.expander("Ablations: does the arrival year help? are the uncertain columns needed?"):
        for f, title in (("regression/ablations/year_ablation.csv", "With vs without ArrivalDateYear"),
                         ("regression/ablations/strict_features_ablation.csv", "Standard vs strict features")):
            d = data.csv(f.replace("outputs/", ""))
            if d is not None:
                st.markdown(f"**{title}**")
                keep = [c for c in d.columns if not c.startswith("cv_rmse_fold") and c != "fold_fingerprint"]
                table(d[keep].round(3))
    with st.expander("Diagnostics: train vs validation, row overlap"):
        for f in ("regression/diagnostics/split_integrity.csv", "regression/diagnostics/val_matched_vs_unmatched.csv"):
            d = data.csv(f)
            if d is not None:
                st.markdown(f"**{f.split('/')[-1]}**")
                table(d.round(3))
