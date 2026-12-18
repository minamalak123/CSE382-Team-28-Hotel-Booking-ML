"""M · Check-in desk: type any booking (or start from an example) and the three SAVED
models predict its nightly rate, cancellation risk and guest segment."""
from __future__ import annotations

import html

import streamlit as st

from src.classification.predict import load_deployed
from src.data.eda import MONTH_ORDER
from src.gui.desk import run_models, staff_cards, suggestion
from src.gui.style import floor_header, note
from src.inference import regression as reg
from src.inference.booking import EXAMPLES

PRICE_MODELS = {"Best accuracy": "main", "Less overfitting": "gap_limited"}
ART_CLF = "artifacts/classification"
NUM_FIELDS = ("ArrivalDateYear", "ArrivalDateDayOfMonth", "LeadTime", "StaysInWeekendNights",
              "StaysInWeekNights", "Adults", "Children", "Babies", "PreviousCancellations",
              "PreviousBookingsNotCanceled", "DaysInWaitingList", "TotalOfSpecialRequests")
CAT_FIELDS = {"MarketSegment": "Market segment", "DistributionChannel": "Distribution channel",
              "CustomerType": "Customer type", "DepositType": "Deposit", "Meal": "Meal plan",
              "ReservedRoomType": "Room type reserved", "Country": "Country", "Agent": "Travel agent ID"}
NO_AGENT = "None (booked direct)"
SHORT = {"Tour group, far ahead": "Tour group", "Direct guest, two weeks out": "Direct guest",
         "Business trip, next week": "Business trip", "Online couple, 3 months out": "Online couple",
         "Online family, summer": "Family"}


@st.cache_resource(show_spinner=False)
def category_options() -> dict:
    """The categories the deployed classifier was trained on, read from its encoder."""
    pipe, _ = load_deployed(ART_CLF)
    prep = pipe.named_steps["prep"]
    enc = prep.named_transformers_["cat"].named_steps["onehot"]
    cols = next(c for n, _, c in prep.transformers_ if n == "cat")
    out = {}
    for col, cats in zip(cols, enc.categories_):
        vals = [str(v) for v in cats if str(v) not in ("Missing", "nan", "None", "infrequent_sklearn")]
        out[col] = sorted(vals, key=lambda v: (len(v), v) if col == "Agent" else v)
    return out


def load_example(name: str) -> None:
    for k, v in EXAMPLES[name].items():
        if k == "Agent":
            v = NO_AGENT if v is None else str(v)
        elif k == "Company":
            v = "" if v is None else str(v)
        elif k == "IsRepeatedGuest":
            v = bool(v)
        st.session_state[f"f_{k}"] = v
    st.session_state.pop("desk_result", None)
    

def booking_from_state() -> dict:
    b = {k: st.session_state[f"f_{k}"] for k in EXAMPLES[next(iter(EXAMPLES))]}
    b["Agent"] = None if b["Agent"] == NO_AGENT else str(b["Agent"])
    b["Company"] = (str(b["Company"]).strip() or None) if b["Company"] is not None else None
    b["IsRepeatedGuest"] = int(bool(b["IsRepeatedGuest"]))
    for k in NUM_FIELDS:
        b[k] = int(b[k])
    b["ADR"] = float(b["ADR"])
    return b


def render() -> None:
    floor_header("M", "Check-in desk", "Enter a booking", "Check in your own guest",
                 ["Enter booking information", "ADR prediction (regression)",
                  "IsCanceled prediction (classification)", "Guest segment (clustering)", "Loads saved artifacts"])
    try:
        options = category_options()
    except FileNotFoundError as e:
        st.error(f"The classification model is not built yet. {e}\n\nOpen the **Back office** floor to build it.")
        return

    if "f_LeadTime" not in st.session_state:
        load_example(next(iter(EXAMPLES)))

    st.markdown("Start from an example or type every field yourself, then press **Check in**.")
    with st.container(key="checkin_examples"):
        cols = st.columns(len(EXAMPLES))
        for col, name in zip(cols, EXAMPLES):
            col.button(SHORT.get(name, name), key=f"ex_{name}", on_click=load_example, args=(name,),
                       help=name, width="stretch")

    left, right = st.columns([1, 1], gap="large")
    with left:
        with st.form("booking"):
            st.markdown("##### Stay")
            a, b, c = st.columns(3)
            a.number_input("Arrival year", 2015, 2030, step=1, key="f_ArrivalDateYear")
            b.selectbox("Arrival month", MONTH_ORDER, key="f_ArrivalDateMonth")
            c.number_input("Arrival day", 1, 31, step=1, key="f_ArrivalDateDayOfMonth")
            a, b, c = st.columns(3)
            a.number_input("Lead days", 0, 800, step=1, key="f_LeadTime",
                           help="Days between booking and arrival (LeadTime)")
            b.number_input("Weekend nts", 0, 20, step=1, key="f_StaysInWeekendNights")
            c.number_input("Week nts", 0, 50, step=1, key="f_StaysInWeekNights")
            st.markdown("##### Guests")
            a, b, c = st.columns(3)
            a.number_input("Adults", 0, 10, step=1, key="f_Adults")
            b.number_input("Children", 0, 10, step=1, key="f_Children")
            c.number_input("Babies", 0, 10, step=1, key="f_Babies")
            a, b, c = st.columns(3)
            a.checkbox("Repeat guest", key="f_IsRepeatedGuest")
            b.number_input("Past cancels", 0, 30, step=1, key="f_PreviousCancellations")
            c.number_input("Past stays", 0, 80, step=1, key="f_PreviousBookingsNotCanceled")
            st.markdown("##### Booking")
            a, b = st.columns(2)
            for i, f in enumerate(("MarketSegment", "DistributionChannel", "CustomerType", "DepositType",
                                   "Meal", "ReservedRoomType", "Country")):
                (a if i % 2 == 0 else b).selectbox(CAT_FIELDS[f], options.get(f, []), key=f"f_{f}")
            b.selectbox("Travel agent ID", [NO_AGENT] + options.get("Agent", []), key="f_Agent")
            a, b, c = st.columns(3)
            a.text_input("Company", key="f_Company", help="Company ID; leave empty if none")
            b.number_input("Wait-list days", 0, 400, step=1, key="f_DaysInWaitingList")
            c.number_input("Requests", 0, 5, step=1, key="f_TotalOfSpecialRequests")
            st.markdown("##### Price")
            a, b = st.columns(2)
            a.number_input("Agreed nightly rate (€)", 0.0, 1000.0, step=1.0, key="f_ADR",
                           help="Known at confirmation. The risk model uses it; the rate model predicts it.")
            b.checkbox("Use predicted rate", key="use_pred_rate",
                       help="Feed the rate model's answer into the risk and segment models.")
            go = st.form_submit_button("Check in", type="primary", width="stretch")
        if go:
            try:
                st.session_state["desk_result"] = run_models(booking_from_state(),
                                                             st.session_state.get("use_pred_rate", False))
            except ValueError as e:
                st.session_state.pop("desk_result", None)
                st.error(str(e))

    with right:
        # Outside the form: switching only redraws the Rate clerk card from the stored result.
        choice = st.segmented_control(
            "Price model", list(PRICE_MODELS), default="Best accuracy", key="price_model",
            help="Best accuracy: tuned XGBoost with the lowest CV RMSE (the official choice). "
                 "Less overfitting: lowest CV RMSE among settings whose train-CV R² gap is at most 5 points."
        ) or "Best accuracy"
        price_model = PRICE_MODELS[choice]
        if price_model == "gap_limited" and "gap_limited" not in reg.available():
            st.warning("The less-overfitting model is not built, so the best-accuracy price is shown. "
                       "Build it with:  \n`python -m src.inference.regression --build --gap-limited`")
            price_model = "main"
        res = st.session_state.get("desk_result")
        if not res:
            note("Fill in the booking and press <b>Check in</b>. The three cards come from the saved "
                 "pipelines in <code>artifacts/</code>; nothing is retrained here.")
            return
        staff_cards(res, stacked=True, price_model=price_model)
        st.caption("The price model only changes the Rate clerk card. \"Use predicted rate\" always sends the "
                   "Best accuracy price to the risk and segment models.")
        st.caption(f"Rate given to the risk and segment models: €{res['rate_used']:.2f}. "
                   "*A segment's past cancel rate only describes the group: clustering never sees IsCanceled.")
        if "cancel" in res:
            key, why = suggestion(res["cancel"]["probability"])
            label = {"accept": "Accept the booking", "deposit": "Ask for a deposit",
                     "cover": "Add overbooking cover"}[key]
            note(f"<b>Front-desk advice: {html.escape(label)}.</b> {html.escape(why)}", "seal")
        with st.expander("What the classifier actually received (after feature engineering)"):
            st.dataframe(res["input"].T.rename(columns={0: "value"}).astype(str), width="stretch")
