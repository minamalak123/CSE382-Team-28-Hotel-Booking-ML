"""L · Front desk: the check-in game. Guests walk in one at a time; the three saved models
advise (real predictions), you make the call, a good call scores 100."""
from __future__ import annotations

import html

import streamlit as st

from src.gui.desk import ACTIONS, run_models, staff_cards, suggestion
from src.gui.style import floor_header
from src.inference.booking import EXAMPLES

GUESTS = [  # (example booking, who, what they say, colour)
    ("Tour group, far ahead", "Guest 1 · a tour group",
     "We're a tour group. Booking 210 days ahead, 2 nights, the non-refundable rate please.", "#FF8A3D"),
    ("Direct guest, two weeks out", "Guest 2 · booked direct",
     "I booked on your own website. Arriving in 18 days, 2 nights, and one special request.", "#7A4FC9"),
    ("Business trip, next week", "Guest 3 · business trip",
     "Just me, one night next week, on the company rate. I've stayed here before.", "#2FA4A0"),
    ("Online couple, 3 months out", "Guest 4 · from a booking site",
     "Found you online. Two of us, arriving in 3 months, no special requests.", "#3B6FD8"),
]


def guest_svg(colour: str, size: int = 110) -> str:
    return (f'<svg width="{size}" height="{int(size * 1.27)}" viewBox="0 0 120 150" role="img" aria-label="Guest">'
            f'<circle cx="52" cy="34" r="22" fill="#F2C9A0"/>'
            f'<path d="M18 150 V92 a34 34 0 0 1 68 0 V150 Z" fill="{colour}"/>'
            f'<rect x="88" y="104" width="28" height="40" rx="6" fill="#6B4A2B"/>'
            f'<rect x="96" y="96" width="12" height="10" rx="3" fill="none" stroke="#6B4A2B" stroke-width="3"/></svg>')


def form_line(b: dict) -> str:
    nights = b["StaysInWeekendNights"] + b["StaysInWeekNights"]
    party = f"{b['Adults']} adult{'s' if b['Adults'] != 1 else ''}"
    if b["Children"]:
        party += f" + {b['Children']} child{'ren' if b['Children'] != 1 else ''}"
    return (f"{b['MarketSegment']} · {b['CustomerType']} · lead {b['LeadTime']} · {nights} night"
            f"{'s' if nights != 1 else ''} · {party} · {b['DepositType']} · €{b['ADR']:.0f} agreed · "
            f"{b['TotalOfSpecialRequests']} request{'s' if b['TotalOfSpecialRequests'] != 1 else ''}")


def predictions(i: int) -> dict:
    cache = st.session_state.setdefault("lobby_preds", {})
    if i not in cache:
        cache[i] = run_models(EXAMPLES[GUESTS[i][0]])
    return cache[i]


def pick(action: str, best: str) -> None:
    if st.session_state.get("lobby_pick"):
        return
    st.session_state["lobby_pick"] = action
    st.session_state["score"] = st.session_state.get("score", 0) + (100 if action == best else 0)


def next_guest() -> None:
    st.session_state["guest"] = (st.session_state.get("guest", 0) + 1) % len(GUESTS)
    st.session_state["lobby_pick"] = None


def render() -> None:
    floor_header("L", "Front desk", "Predict a booking", "Check a guest in with all three models",
                 ["ADR prediction", "IsCanceled prediction", "Segment", "Selected models shown", "Saved artifacts"])
    i = st.session_state.setdefault("guest", 0)
    name, who, say, colour = GUESTS[i]
    booking = EXAMPLES[name]
    with st.spinner("The staff are reading the booking ..."):
        res = predictions(i)

    left, right = st.columns([5, 7], gap="medium")
    with left:
        queue = "".join(
            '<div style="display:flex;flex-direction:column;align-items:center;gap:2px;padding:6px 8px;'
            'border-radius:12px;color:#6B4A2B;font-size:11px;font-weight:600;'
            + ("background:#fff;box-shadow:0 0 0 2px #FF8A3D" if j == i else "opacity:.45" if j < i else "")
            + f'">{guest_svg(g[3], 30)}{"At desk" if j == i else "Done" if j < i else "Waiting"}</div>'
            for j, g in enumerate(GUESTS))
        st.markdown(
            f'<div class="desk"><p class="tag">A guest walks in</p>'
            f'<div style="display:flex;gap:14px;align-items:flex-end">{guest_svg(colour)}'
            f'<div class="bubble"><b>{html.escape(who)}</b>{html.escape(say)}</div></div>'
            f'<div style="height:16px;background:#8A5A2F;border-radius:6px;margin:12px 0"></div>'
            f'<div class="form-line"><b>Booking form:</b> {html.escape(form_line(booking))}</div>'
            f'<p class="tag" style="margin-top:22px">Waiting in line</p>'
            f'<div style="display:flex;gap:10px">{queue}</div></div>', unsafe_allow_html=True)

    with right:
        staff_cards(res)
        st.markdown("")
        best, why = suggestion(res["cancel"]["probability"]) if "cancel" in res else ("accept", "")
        picked = st.session_state.get("lobby_pick")
        css = []
        if picked:
            for key, _ in ACTIONS:
                look = ("background:#1F9D63;border-color:#1F9D63" if key == best else
                        "background:#3A2F70;border-color:#FF7A7A" if key == picked else
                        "background:#3A2F70;border-color:#3A2F70")
                text = "#fff" if key == best else "#FFB4B4" if key == picked else "#B9B0E8"
                css.append(f".st-key-call_{key} button {{ {look} !important; }} "
                           f".st-key-call_{key} button p {{ color: {text} !important; }}")
        if css:
            st.markdown("<style>" + "\n".join(css) + "</style>", unsafe_allow_html=True)
        with st.container(key="yourcall"):
            st.markdown('<p class="floor-tag">Your call</p>', unsafe_allow_html=True)
            cols = st.columns(3)
            for col, (key, label) in zip(cols, ACTIONS):
                col.button(label, key=f"call_{key}", on_click=pick, args=(key, best), width="stretch")
            if picked:
                good = picked == best
                text = ("+100. Good call! " if good else "No points this time. ") + why
                bg, fg = ("#1C4D3A", "#B6F5D6") if good else ("#4A2236", "#FFD0D9")
            else:
                text, bg, fg = "Pick one. A good call earns 100 points.", "#231A52", "#B9B0E8"
            st.markdown(f'<div style="border-radius:12px;padding:10px 14px;font-size:15px;background:{bg};'
                        f'color:{fg};margin:4px 0 10px">{html.escape(text)}</div>', unsafe_allow_html=True)
            _, nb = st.columns([3, 1])
            nb.button("Next guest", key="next_guest", on_click=next_guest, width="stretch")
        st.caption("Every number here comes from the saved pipelines in artifacts/. The call rule "
                   "(≥70% cover, ≥40% deposit) is a front-desk policy on top of the risk model. "
                   "*A segment's past cancel rate only describes the group. Try your own booking at the Check-in desk.")
