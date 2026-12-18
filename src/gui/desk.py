"""Shared by the Lobby (game) and the Check-in desk: run the three saved models on one
booking and draw the three staff cards (Rate clerk, Risk officer, Concierge)."""
from __future__ import annotations

import html
import warnings

import streamlit as st

from src.classification.predict import predict_cancellation
from src.gui import data
from src.gui.style import RISK
from src.inference import clustering as clu
from src.inference import regression as reg
from src.inference.booking import task_input

ACTIONS = (("accept", "Accept booking"), ("deposit", "Ask for a deposit"), ("cover", "Overbooking cover"))


def run_models(booking: dict, use_predicted_rate: bool = False) -> dict:
    """ADR, cancellation and segment for one booking, from the saved pipelines only.
    Missing artifacts are reported in 'problems' instead of crashing the page."""
    out, problems = {"booking": booking}, []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out["adr"] = reg.predict_adr(booking)
        except FileNotFoundError as e:
            problems.append(str(e))
        if "gap_limited" in reg.available():      # optional second price model (TA feedback)
            out["adr_gap"] = reg.predict_adr(booking, "gap_limited")
        rated = dict(booking)
        if use_predicted_rate and "adr" in out:
            rated["ADR"] = round(out["adr"]["adr"], 2)
        out["rate_used"] = rated["ADR"]
        try:
            out["cancel"] = predict_cancellation(rated)
        except FileNotFoundError as e:
            problems.append(str(e))
        try:
            out["segment"] = clu.assign_segment(rated)
        except FileNotFoundError as e:
            problems.append(str(e))
        out["input"] = task_input(rated, "classification")
    out["warnings"] = sorted({str(w.message) for w in caught if "was not seen in training" in str(w.message)})
    out["problems"] = problems
    return out


def suggestion(p: float) -> tuple[str, str]:
    """The front-desk rule on top of the risk model (a policy, not part of the model)."""
    if p >= 0.7:
        return "cover", f"At {p:.0%} risk, keep the room sellable with overbooking cover."
    if p >= 0.4:
        return "deposit", f"At {p:.0%} risk, a deposit helps lock the booking in."
    return "accept", f"Only {p:.0%} risk and a fair rate. Just accept it."


PRICE_SELECTION = {"main": "regression/selection_frozen.json",
                   "gap_limited": "regression/selection_gap_frozen.json"}


def model_feet(price_model: str = "main") -> dict:
    """One line per staff card: which saved model answered, and its scores.
    price_model picks whose name and scores the Rate clerk footer shows (default: the main choice)."""
    feet = {}
    sel = data.jsn(PRICE_SELECTION[price_model])
    t = reg.selected_test_scores(price_model)
    if sel:
        tag = ", gap-limited" if price_model == "gap_limited" else ""
        feet["reg"] = (f"{data.nice(sel['selected_model'])}, tuned{tag}<br>CV RMSE {sel['cv_RMSE_mean']:.1f}"
                       + (f" · test R² {t['test_R2']:.2f}" if t else f" · R² {sel['cv_R2_mean']:.2f}"))
    meta = data.jsn("classification/final_meta.json", root=data.ART)
    if meta:
        ts = meta.get("test_scores", {})
        feet["clf"] = (f"{data.nice(meta['model'])}, tuned<br>"
                       + (f"test F1 {ts['test_f1']:.3f} · ROC-AUC {ts['test_roc_auc']:.2f}" if ts
                          else f"val F1 {meta.get('val_f1', 0):.3f}"))
    for name in clu.available()[:1]:
        ev = data.csv(f"clustering/{name}_tuned_eval.csv")
        if ev is not None:
            r = ev.iloc[0]
            feet["clu"] = (f"{data.nice(name)}, tuned<br>{int(r['n_clusters'])} segments · "
                           f"silhouette {r['silhouette']:.2f}")
    return feet


def staff_cards(res: dict, stacked: bool = False, price_model: str = "main") -> None:
    """The three white cards of the mockup, filled with the real predictions.
    stacked=True puts them under each other (for a narrow column).
    price_model="gap_limited" makes the gap-limited price the big number on the Rate clerk card
    (the main price becomes the small line). Display only: the other cards are not affected.
    The default "main" keeps the original card."""
    if price_model == "gap_limited" and "adr_gap" not in res:
        price_model = "main"                      # gap-limited model not built: fall back
    feet = model_feet(price_model)
    cols = [st.container() for _ in range(3)] if stacked else st.columns(3)
    with cols[0]:
        if "adr" in res:
            if price_model == "gap_limited":
                big, small = res["adr_gap"]["adr"], f'best-accuracy model: <b>€{res["adr"]["adr"]:.0f}</b>'
            else:
                big = res["adr"]["adr"]
                small = f'gap-limited model: <b>€{res["adr_gap"]["adr"]:.0f}</b>' if "adr_gap" in res else ""
            st.markdown(
                f'<div class="staff"><p class="label">Rate clerk</p><p class="kind">regression · ADR</p>'
                f'<div class="big">€{big:.0f}</div><p class="small">per night</p>'
                + (f'<p class="small">{small}</p>' if small else "")
                + f'<div class="foot">{feet.get("reg", "")}</div></div>', unsafe_allow_html=True)
    with cols[1]:
        if "cancel" in res:
            p = res["cancel"]["probability"]
            colour = RISK["high"] if p >= 0.6 else RISK["mid"] if p >= 0.3 else RISK["low"]
            verdict = "Cancels" if res["cancel"]["label"] else "Stays"
            st.markdown(
                f'<div class="staff"><p class="label">Risk officer</p><p class="kind">classification · IsCanceled</p>'
                f'<div class="big" style="color:{colour}">{verdict}</div>'
                f'<div style="height:8px;background:#ECE8F7;border-radius:4px;margin-top:6px">'
                f'<div style="height:8px;border-radius:4px;background:{colour};width:{p * 100:.0f}%"></div></div>'
                f'<p class="small">{p:.0%} chance of cancelling</p>'
                f'<div class="foot">{feet.get("clf", "")}</div></div>', unsafe_allow_html=True)
    with cols[2]:
        if "segment" in res:
            s, prof = res["segment"], res["segment"]["profile"]
            extra = (f"{prof.get('size_pct', 0):.1f}% of guests · {prof.get('cancel_rate_profile_only', 0):.0%} "
                     "cancelled*") if prof else ""
            if s["probability"] is not None:
                extra += f" · fit {s['probability']:.0%}"
            st.markdown(
                f'<div class="staff"><p class="label">Concierge</p><p class="kind">clustering · segment {s["cluster"]}</p>'
                f'<div class="name">{html.escape(s["name"])}</div><p class="small">{extra}</p>'
                f'<div class="foot">{feet.get("clu", "")}</div></div>', unsafe_allow_html=True)
    for p in res.get("problems", []):
        st.warning(p + "  \nBuild it on the **Back office** floor.")
    for w in res.get("warnings", []):
        st.info(w)
