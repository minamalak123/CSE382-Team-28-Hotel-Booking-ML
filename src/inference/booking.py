"""One booking, typed or picked in the GUI, turned into the exact input each model expects.

The raw fields are the 24 the classification model needs (src/classification/predict.py,
REQUIRED_FIELDS): everything known at the prediction point, booking confirmation. Leak
columns (ReservationStatus, AssignedRoomType, ...) are refused there, so they can never
reach any model from here either.
"""
from __future__ import annotations

import calendar

import pandas as pd

from src.classification.predict import REQUIRED_FIELDS, check_plausible, validate_booking
from src.data.eda import CONFIG_PATH, MONTH_ORDER, load_config
from src.features.feature_lists import add_engineered_features, get_feature_lists

# Typical bookings the front desk can load with one click. Values are plausible H2
# bookings; the predictions shown for them always come from the saved models.
EXAMPLES: dict[str, dict] = {
    "Tour group, far ahead": {
        "LeadTime": 210, "ArrivalDateYear": 2017, "ArrivalDateMonth": "May",
        "ArrivalDateDayOfMonth": 12, "StaysInWeekendNights": 0, "StaysInWeekNights": 2,
        "Adults": 2, "Children": 0, "Babies": 0, "Meal": "BB", "Country": "PRT",
        "MarketSegment": "Groups", "DistributionChannel": "TA/TO", "IsRepeatedGuest": 0,
        "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 0, "ReservedRoomType": "A",
        "DepositType": "Non Refund", "Agent": "1", "Company": None, "DaysInWaitingList": 0,
        "CustomerType": "Transient", "ADR": 80.0, "TotalOfSpecialRequests": 0,
    },
    "Direct guest, two weeks out": {
        "LeadTime": 18, "ArrivalDateYear": 2017, "ArrivalDateMonth": "April",
        "ArrivalDateDayOfMonth": 21, "StaysInWeekendNights": 1, "StaysInWeekNights": 1,
        "Adults": 2, "Children": 0, "Babies": 0, "Meal": "BB", "Country": "FRA",
        "MarketSegment": "Direct", "DistributionChannel": "Direct", "IsRepeatedGuest": 0,
        "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 0, "ReservedRoomType": "D",
        "DepositType": "No Deposit", "Agent": None, "Company": None, "DaysInWaitingList": 0,
        "CustomerType": "Transient", "ADR": 114.0, "TotalOfSpecialRequests": 1,
    },
    "Business trip, next week": {
        "LeadTime": 7, "ArrivalDateYear": 2017, "ArrivalDateMonth": "March",
        "ArrivalDateDayOfMonth": 8, "StaysInWeekendNights": 0, "StaysInWeekNights": 1,
        "Adults": 1, "Children": 0, "Babies": 0, "Meal": "BB", "Country": "DEU",
        "MarketSegment": "Corporate", "DistributionChannel": "Corporate", "IsRepeatedGuest": 1,
        "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 3, "ReservedRoomType": "A",
        "DepositType": "No Deposit", "Agent": None, "Company": "40", "DaysInWaitingList": 0,
        "CustomerType": "Transient", "ADR": 79.0, "TotalOfSpecialRequests": 0,
    },
    "Online couple, 3 months out": {
        "LeadTime": 90, "ArrivalDateYear": 2017, "ArrivalDateMonth": "August",
        "ArrivalDateDayOfMonth": 3, "StaysInWeekendNights": 1, "StaysInWeekNights": 2,
        "Adults": 2, "Children": 0, "Babies": 0, "Meal": "BB", "Country": "PRT",
        "MarketSegment": "Online TA", "DistributionChannel": "TA/TO", "IsRepeatedGuest": 0,
        "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 0, "ReservedRoomType": "A",
        "DepositType": "No Deposit", "Agent": "9", "Company": None, "DaysInWaitingList": 0,
        "CustomerType": "Transient", "ADR": 105.0, "TotalOfSpecialRequests": 0,
    },
    "Online family, summer": {
        "LeadTime": 90, "ArrivalDateYear": 2017, "ArrivalDateMonth": "August",
        "ArrivalDateDayOfMonth": 3, "StaysInWeekendNights": 2, "StaysInWeekNights": 3,
        "Adults": 2, "Children": 2, "Babies": 0, "Meal": "BB", "Country": "ESP",
        "MarketSegment": "Online TA", "DistributionChannel": "TA/TO", "IsRepeatedGuest": 0,
        "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 0, "ReservedRoomType": "F",
        "DepositType": "No Deposit", "Agent": "9", "Company": None, "DaysInWaitingList": 0,
        "CustomerType": "Transient", "ADR": 190.0, "TotalOfSpecialRequests": 2,
    },
}

PLACEHOLDER_ADR = 100.0   # regression never reads ADR; validation just needs a legal value

assert all(set(b) == set(REQUIRED_FIELDS) for b in EXAMPLES.values()), "examples out of date"


def engineered_frame(booking: dict) -> pd.DataFrame:
    """Validate with the same rules the classification model uses (and the same row
    filter as training), then add the engineered columns. Raises ValueError with a
    readable message on a bad booking."""
    try:
        frame = validate_booking(booking)
        year, month, day = (int(frame.at[0, "ArrivalDateYear"]), frame.at[0, "ArrivalDateMonth"],
                            int(frame.at[0, "ArrivalDateDayOfMonth"]))
        if not 1 <= day <= calendar.monthrange(year, MONTH_ORDER.index(month) + 1)[1]:
            raise ValueError(f"{month} {year} has no day {day}")
        check_plausible(frame, load_config(CONFIG_PATH)["data"]["max_valid_adr"])
        return add_engineered_features(frame)
    except (ValueError, TypeError) as err:
        raise ValueError(f"Invalid booking: {err}") from err


def task_input(booking: dict, task: str) -> pd.DataFrame:
    """The one-row frame a saved `task` pipeline expects, in its column order."""
    fl = get_feature_lists(task)
    return engineered_frame(booking)[fl["numeric"] + fl["categorical"]]


def with_adr(booking: dict, adr: float | None) -> dict:
    """Copy of the booking with ADR set (the regression input has no ADR of its own)."""
    out = dict(booking)
    out["ADR"] = PLACEHOLDER_ADR if adr is None else float(adr)
    return out
