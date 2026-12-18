"""The hotel: a lift in the sidebar with one floor per part of the project."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.gui import (back_office, checkin_desk, data_vault, detective_room, engine_room, guest_lounge, lobby,
                     price_arena, risk_radar, shrink_lab)
from src.gui.style import apply_theme, set_header_slot

FLOORS = [  # (code, name, task, module, panel colour key) - top floor first, like a lift panel
    ("7F", "Detective room", "Leakage audit", detective_room, "detective"),
    ("6F", "Engine room", "Hyperparameter tuning", engine_room, "engine"),
    ("5F", "Guest lounge", "Clustering", guest_lounge, "lounge"),
    ("4F", "Shrink lab", "PCA and LDA", shrink_lab, "lab"),
    ("3F", "Risk radar", "Classification", risk_radar, "radar"),
    ("2F", "Price arena", "Regression", price_arena, "arena"),
    ("1F", "Data vault", "Data and preprocessing", data_vault, "vault"),
    ("M", "Check-in desk", "Enter your own booking", checkin_desk, "checkin"),
    ("L", "Front desk", "Play: check guests in", lobby, None),
    ("B", "Back office", "Train or load models", back_office, "back"),
]
CODES = [f[0] for f in FLOORS]
LABELS = [f"{code} · {name}" for code, name, *_ in FLOORS]   # kept for tests
ARTIFACTS = ("artifacts/classification/final_pipeline.joblib", "artifacts/regression/final_model.joblib",
             "artifacts/gmm_tuned.joblib")


def go(code: str) -> None:
    st.session_state["floor"] = code


def sidebar() -> str:
    current = st.session_state.setdefault("floor", "L")
    with st.sidebar:
        with st.container(key="tower"):
            st.markdown('<div class="sign"><div>HOTEL H2</div><p>One floor per part of the project</p></div>',
                        unsafe_allow_html=True)
            for code, name, task, *_ in FLOORS:
                st.button(f"**{code}** · **{name}**  \n{task}", key=f"lift_{code}", on_click=go, args=(code,),
                          type="primary" if code == current else "secondary", width="stretch")
            st.markdown('<div class="door"></div>', unsafe_allow_html=True)
        st.caption("CSE382 · Team 28 · City Hotel (H2) booking demand")
    return st.session_state["floor"]


def topbar() -> None:
    ready = sum(Path(p).exists() for p in ARTIFACTS)
    state = "loaded from artifacts/" if ready == 3 else f"{ready} of 3 ready (Back office)"
    colour = "#3DDC97" if ready == 3 else "#FFC857"
    moon = ('<svg width="28" height="28" viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z" fill="#FFC857"/></svg>')
    st.markdown(
        f'<div class="topbar"><div class="brand">{moon}<span>Hotel H2 <span style="color:#FFC857">· night shift'
        f'</span></span></div><div class="chips"><span class="chip">Models <b style="color:{colour}">{state}</b></span>'
        f'<span class="chip">Guest <b>{st.session_state.get("guest", 0) + 1}</b> of 4</span>'
        f'<span class="chip gold">Score <b>{st.session_state.get("score", 0)}</b></span></div></div>',
        unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="Hotel H2 · night shift", page_icon="🌙", layout="wide",
                       initial_sidebar_state="expanded")
    apply_theme()
    code = sidebar()
    _, _, _, module, panel = FLOORS[CODES.index(code)]
    head = st.container()
    with head:
        topbar()
    set_header_slot(head)
    if panel:
        with st.container(key=f"panel_{panel}"):
            module.render()
    else:
        module.render()
