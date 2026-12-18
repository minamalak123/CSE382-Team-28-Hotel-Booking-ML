"""Night-shift look shared by every floor: deep indigo page, a glowing hotel sign, warm
yellow for the active floor, and one coloured panel per floor (like the mockup)."""
from __future__ import annotations

import html
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

PAGE = "#170F38"
PANEL = "#241A55"
CHIP = "#2C2163"
LINE = "#3B2C85"
INK = "#F1EEFF"
MUTED = "#B9B0E8"
YELLOW = "#FFC857"
PINK = "#FF5D8F"
MINT = "#3DDC97"
DEEP = "#1D1640"          # text on white / yellow
TEAL = MINT
SAGE = MINT
SAND = YELLOW
CORAL = "#FF8A3D"
BLUE = "#5AB8FF"
SERIES = [MINT, YELLOW, BLUE, "#FF8FB0", "#B79CFF", CORAL, "#7FD1C7", "#E3C9F0"]
BASELINE_GREY = "#8C84B8"
RISK = {"high": "#D9480F", "mid": "#B7791F", "low": "#1F9D63"}

# Each floor's body sits in st.container(key="panel_<id>"); these give it its colour.
PANELS = {
    "vault": "background:#13244A;border:2px solid #2B6CB0",
    "arena": "background:linear-gradient(160deg,#3B0D2E,#1A0B2E);border:2px solid #FF5D8F",
    "radar": "background:#06141F;border:2px solid #1F6B57",
    "lab": "background:#0D2A22;border:2px solid #2F8F6B",
    "lounge": "background:#2A1036;border:2px solid #B0306A",
    "engine": "background:#1C2630;border:2px solid #E8833A",
    "detective": ("background-color:#6B4A2E;background-image:radial-gradient(#7E5A39 1.5px,transparent 1.5px);"
                  "background-size:14px 14px;border:10px solid #4A3018"),
    "checkin": f"background:{PANEL};border:2px solid {LINE}",
    "back": "background:#1E1A3A;border:2px solid #4B3E99",
}

_panel_css = "\n".join(f".st-key-panel_{k} {{ {v}; border-radius: 20px; padding: 20px 22px; }}"
                       for k, v in PANELS.items())

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
.stApp {{ background: radial-gradient(1200px 500px at 70% -10%, #3A2A86 0%, {PAGE} 60%) fixed; }}
.stApp, .stApp p, .stApp label, .stApp li {{ font-family: Inter, sans-serif; }}
h1, h2, h3, h4, h5, .h {{ font-family: 'Space Grotesk', sans-serif !important; color: {INK}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: {PAGE}; border-right: 1px solid {LINE}; }}
.st-key-tower {{ background: {PANEL}; border: 2px solid {LINE}; border-radius: 20px 20px 8px 8px;
  padding: 16px 12px 0; }}
.st-key-tower button {{ width: 100%; min-height: 54px; justify-content: flex-start; text-align: left;
  border-radius: 12px; background: #33296B; color: #E9E4FF; border: 2px solid #3F3480; }}
.st-key-tower button > div, .st-key-tower button [data-testid="stMarkdownContainer"] {{ justify-content: flex-start;
  text-align: left; width: 100%; }}
.st-key-tower button p {{ font-size: 12px; line-height: 1.35; text-align: left; color: #C9C2EE; margin: 0; }}
.st-key-tower button strong {{ font-size: 15px; color: #fff; }}
.st-key-tower button[kind="primary"] strong, .st-key-tower button[data-testid="stBaseButton-primary"] strong {{ color: #2A1B10; }}
.st-key-tower button:hover {{ border-color: {YELLOW}; color: #fff; }}
.st-key-tower button[kind="primary"], .st-key-tower button[data-testid="stBaseButton-primary"] {{
  background: {YELLOW}; color: #2A1B10; border-color: #FFE3A3; box-shadow: 0 0 18px rgba(255,200,87,.45); }}
.st-key-tower button[kind="primary"] p, .st-key-tower button[data-testid="stBaseButton-primary"] p {{ color: #2A1B10; }}
.sign {{ text-align: center; margin-bottom: 10px; }}
.sign div {{ display: inline-block; padding: 5px 14px; border: 2px solid {PINK}; border-radius: 10px;
  color: #FF8FB0; font: 700 18px 'Space Grotesk', sans-serif; letter-spacing: .12em; text-shadow: 0 0 12px {PINK}; }}
.sign p {{ margin: 6px 0 0; font-size: 12px; color: {MUTED}; }}
.door {{ width: 64px; height: 40px; background: {YELLOW}; border-radius: 32px 32px 0 0; opacity: .9; margin: 10px auto 0; }}
.topbar {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
  margin: -30px 0 14px; }}
.topbar .brand {{ font: 700 22px 'Space Grotesk', sans-serif; color: #fff; display: flex; align-items: center; gap: 10px; }}
.chips {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.chip {{ background: {CHIP}; border-radius: 999px; padding: 8px 14px; font-size: 14px; color: #E9E4FF; }}
.chip.gold {{ background: {YELLOW}; color: #2A1B10; }}
.floor-tag {{ font-size: 12px; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; color: {YELLOW}; margin: 0; }}
.floor-title {{ font: 700 30px 'Space Grotesk', sans-serif; color: #fff; margin: 4px 0 10px; }}
.asks {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 0 0 16px; }}
.ask {{ display: inline-flex; align-items: center; gap: 6px; border: 1px solid #4B3E99; border-radius: 999px;
  padding: 5px 11px; font-size: 12px; color: #D9D2FF; }}
.ask:before {{ content: ""; width: 8px; height: 8px; border-radius: 50%; background: {MINT}; }}
.tile {{ background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.12); border-radius: 14px;
  padding: 14px 16px; height: 100%; color: {INK}; }}
.tile .label {{ font-size: 12px; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; color: {MUTED}; margin: 0; }}
.tile .value {{ font: 700 30px 'Space Grotesk', sans-serif; color: #fff; line-height: 1.15; margin: 6px 0 2px; }}
.tile .value.small {{ font-size: 18px; line-height: 1.3; }}
.tile .sub {{ font-size: 13px; color: {MUTED}; margin: 0; }}
.tile .foot {{ font-size: 12px; color: {MUTED}; border-top: 1px solid rgba(255,255,255,.12); margin-top: 10px; padding-top: 8px; }}
.tone-risk {{ border-left: 5px solid {CORAL}; }}
.tone-safe {{ border-left: 5px solid {MINT}; }}
.tone-mid {{ border-left: 5px solid {YELLOW}; }}
.tone-info {{ border-left: 5px solid {BLUE}; }}
.note {{ background: rgba(61,220,151,.10); border-left: 4px solid {MINT}; border-radius: 10px; padding: 10px 14px;
  color: {INK}; font-size: 14px; margin: 4px 0 10px; }}
.seal {{ border: 2px dashed {YELLOW}; border-radius: 12px; padding: 12px 14px; color: #fff; font-size: 14px; margin: 4px 0 10px; }}
.badge {{ display: inline-block; border-radius: 999px; padding: 2px 9px; font-size: 11px; font-weight: 700; color: #fff; }}
.timeline {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; position: relative; margin: 8px 0 4px;
  background: #FFFDF6; border-radius: 4px; padding: 16px 12px; box-shadow: 0 6px 14px rgba(0,0,0,.25); }}
.timeline:before {{ content: ""; position: absolute; left: 6%; right: 6%; top: 26px; height: 4px; background: #C8102E; }}
.stage {{ position: relative; text-align: center; font-size: 12px; color: #4A3A28; }}
.stage .dot {{ width: 20px; height: 20px; border-radius: 50%; margin: 0 auto 6px; border: 3px solid #fff; }}
.stage strong {{ display: block; color: #2B2116; font-size: 13px; margin-bottom: 4px; }}
.sticky {{ position: relative; padding: 18px 14px 14px; color: #2B2116; font-size: 13px; line-height: 1.5;
  box-shadow: 0 6px 14px rgba(0,0,0,.3); height: 100%; }}
.sticky .pin {{ position: absolute; top: -8px; left: 50%; width: 16px; height: 16px; margin-left: -8px; border-radius: 50%;
  background: #D7263D; box-shadow: 0 2px 3px rgba(0,0,0,.4); }}
.guest-card {{ background: #fff; border-radius: 14px; overflow: hidden; margin-bottom: 14px; }}
.guest-card .top {{ padding: 6px 10px; color: #fff; font-size: 11px; font-weight: 700; display: flex; justify-content: space-between; }}
.guest-card .body {{ padding: 10px 12px; font-size: 12px; color: #5E4458; }}
.guest-card .body strong {{ color: #2A1030; font: 700 14px 'Space Grotesk', sans-serif; display: block; margin-bottom: 4px; }}
/* lobby */
.desk {{ background: linear-gradient(#FFF6E6, #FFE9C2); border-radius: 18px; padding: 18px; color: #2A1B10; height: 100%; }}
.desk .tag {{ font-size: 12px; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; color: #9A5B13; margin: 0 0 10px; }}
.bubble {{ flex: 1; background: #fff; border-radius: 16px; padding: 12px 14px; font-size: 16px; line-height: 1.45;
  box-shadow: 0 4px 10px rgba(90,50,0,.12); color: #2A1B10; }}
.bubble b {{ display: block; font-size: 13px; color: #9A5B13; margin-bottom: 4px; }}
.form-line {{ background: #fff; border-radius: 12px; padding: 10px 12px; font-size: 13px; line-height: 1.5; color: #2A1B10; }}
.staff {{ background: #fff; color: {DEEP}; border-radius: 16px; padding: 16px; height: 100%; margin-bottom: 12px; }}
.staff .label {{ font-size: 12px; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; color: #5B4BB5; margin: 0; }}
.staff .kind {{ font-size: 12px; color: #5E5880; margin: 2px 0 8px; }}
.staff .big {{ font: 700 30px 'Space Grotesk', sans-serif; line-height: 1.1; white-space: nowrap; }}
.staff .name {{ font: 700 17px 'Space Grotesk', sans-serif; line-height: 1.25; }}
.staff .small {{ font-size: 12px; color: #5E5880; margin: 4px 0 0; }}
.staff .foot {{ font-size: 12px; color: #5E5880; border-top: 1px solid #ECE8F7; margin-top: 10px; padding-top: 8px; }}
.st-key-yourcall {{ background: {CHIP}; border-radius: 16px; padding: 16px; }}
.st-key-yourcall button {{ height: 46px; padding: 0 8px; border-radius: 12px; background: #fff; color: {DEEP}; border: 2px solid #fff; font-weight: 600; }}
.st-key-yourcall button p {{ color: {DEEP}; font-weight: 600; font-size: 14px; white-space: nowrap; }}
.st-key-next_guest button {{ background: {YELLOW} !important; border-color: {YELLOW} !important; }}
.st-key-checkin_examples button {{ background: {CHIP}; border: 1px solid #4B3E99; color: #E9E4FF; border-radius: 999px; }}
[data-testid="stImage"] img, [data-testid="stFullScreenFrame"] img {{ max-width: 820px; border-radius: 10px; }}
{_panel_css}
</style>
"""

_head = {"slot": None}


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def set_header_slot(slot) -> None:
    """app.py reserves a place above each floor's panel; floor_header writes there."""
    _head["slot"] = slot


def floor_header(code: str, name: str, task: str, title: str, asks: list[str]) -> None:
    chips = "".join(f'<span class="ask">{html.escape(a)}</span>' for a in asks)
    block = (f'<p class="floor-tag">{code} · {html.escape(name)} · {html.escape(task)}</p>'
             f'<div class="floor-title">{html.escape(title)}</div>'
             f'<div class="asks" title="Project requirements shown on this floor">{chips}</div>')
    (_head["slot"] or st).markdown(block, unsafe_allow_html=True)


def card(label: str, value: str, sub: str = "", foot: str = "", tone: str = "info", small: bool = False) -> None:
    st.markdown(
        f'<div class="tile tone-{tone}"><p class="label">{html.escape(label)}</p>'
        f'<div class="value{" small" if small else ""}">{html.escape(value)}</div><p class="sub">{html.escape(sub)}</p>'
        + (f'<div class="foot">{foot}</div>' if foot else "") + "</div>",
        unsafe_allow_html=True)


def note(text: str, kind: str = "note") -> None:
    st.markdown(f'<div class="{kind}">{text}</div>', unsafe_allow_html=True)


def figure(path: str | Path, caption: str | None = None, width: int | str = "stretch") -> None:
    """Show a saved figure (at a readable size), or say which script makes it."""
    path = Path(path)
    if path.exists():
        st.image(str(path), caption=caption, width=width)
    else:
        st.info(f"`{path}` is not there yet: run the script that writes it (see the Back office).")


def table(df: pd.DataFrame, height: int | None = None, highlight: str | None = None) -> None:
    """A read-only table, tall enough to show every row (up to ~16 at once);
    `highlight` names a True/False column whose True rows are lit up."""
    height = height or min(36 * (len(df) + 1) + 4, 600)
    if highlight and highlight in df.columns:
        mask = df[highlight].astype(str) == "True"
        styler = (df.style.apply(lambda r: ["background-color: rgba(255,200,87,.28)" if mask.loc[r.name] else ""
                                            for _ in r], axis=1)
                  .format(precision=3))
        st.dataframe(styler, hide_index=True, width="stretch", height=height)
    else:
        st.dataframe(df, hide_index=True, width="stretch", height=height)


def show_chart(chart: alt.Chart) -> None:
    """Charts drawn for a dark panel: light labels, faint grid, the night palette."""
    chart = (chart.configure(background="transparent", font="Inter, sans-serif")
             .configure_view(stroke=None)
             .configure_axis(labelColor="#CFC8F0", titleColor=MUTED, gridColor="rgba(255,255,255,0.08)",
                             domainColor="rgba(255,255,255,0.2)", tickColor="rgba(255,255,255,0.2)",
                             labelFontSize=12, titleFontSize=12, titleFontWeight=600)
             .configure_legend(labelColor=INK, titleColor=MUTED, labelFontSize=12)
             .configure_range(category=SERIES))
    st.altair_chart(chart, width="stretch", theme=None)


def before_after_chart(df: pd.DataFrame, label: str, before: str, after: str, title: str,
                       lower_is_better: bool = False, highlight: str | None = None) -> alt.Chart:
    """Dumbbell chart: one row per model, grey dot = baseline, mint dot = tuned,
    a yellow diamond on the deployed model."""
    rows = []
    for _, r in df.iterrows():
        rows.append({"model": r[label], "stage": "baseline", "value": r[before]})
        rows.append({"model": r[label], "stage": "tuned", "value": r[after]})
    long = pd.DataFrame(rows)
    order = list(df.sort_values(after, ascending=lower_is_better)[label])
    y = alt.Y("model:N", sort=order, title=None, axis=alt.Axis(labelFontWeight=500))
    x = alt.X("value:Q", title=title + ("  (lower is better)" if lower_is_better else "  (higher is better)"),
              scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=6))
    line = alt.Chart(long).mark_line(color=BASELINE_GREY, strokeWidth=3).encode(x=x, y=y, detail="model:N")
    dots = alt.Chart(long).mark_circle(size=170, opacity=1).encode(
        x=x, y=y,
        color=alt.Color("stage:N", scale=alt.Scale(domain=["baseline", "tuned"], range=[BASELINE_GREY, MINT]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["model", "stage", alt.Tooltip("value:Q", format=".4f")])
    chart = line + dots
    if highlight:
        star = alt.Chart(long[(long.model == highlight) & (long.stage == "tuned")]).mark_point(
            shape="diamond", size=420, filled=False, color=YELLOW, strokeWidth=2.5).encode(x=x, y=y)
        chart = chart + star
    return chart.properties(height=max(170, 46 * len(df)))
