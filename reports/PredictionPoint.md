# Prediction Point and Per-Task Feature Lists

Code: `src/features/feature_lists.py` (single source of truth). Tests: `tests/test_feature_lists.py`.
Generated tables: `outputs/features/` (`column_audit.csv`, `feature_lists.json`, `leakage_evidence.csv`).

## 1. Prediction point

**Booking confirmation:** the moment the hotel confirms a reservation to the customer. We make one prediction per booking.

A column may be used as a feature only if its value is final at that moment. Anything written later (at check-in, at cancellation or during the stay) is excluded from **every** task, because a deployed model would not have it.

| Task | Question answered at confirmation | Target |
|---|---|---|
| Regression | What average daily rate (ADR) will this booking have? | `ADR` |
| Classification | Will this booking be canceled? | `IsCanceled` |
| Clustering | Which booking profile does this booking belong to? | none (`IsCanceled` used only to profile clusters afterwards) |

## 2. Column audit (all 31 raw columns)

| Tier | Columns | Decision |
|---|---|---|
| Leak | `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `RequiredCarParkingSpaces` | Never used |
| Uncertain | `TotalOfSpecialRequests`, `Country` | Used by default; removed in a strict ablation run |
| Dropped | `ArrivalDateWeekNumber` (redundant with month + day), `Company` (95.24% missing in train → `HasCompany` flag) | Not used |
| Target | `ADR`, `IsCanceled` | `ADR` is the regression target and a valid feature for classification/clustering (price agreed at booking); `IsCanceled` is never a feature |
| Safe | All other 20 columns | Used where relevant |

20 safe + 2 uncertain + 5 leak + 2 target + 2 dropped = 31 columns.

### Evidence (training split only, n = 47,496, base cancel rate 41.78%)

Values from `outputs/features/leakage_evidence.csv`.

| Check | n in group | Cancel rate in group | Cancel rate otherwise | Verdict |
|---|---:|---:|---:|---|
| `RequiredCarParkingSpaces > 0` | 1,144 | **0.00%** | 42.82% | Leak: recorded on arrival |
| `AssignedRoomType != ReservedRoomType` | 4,224 | 5.35% | 45.34% | Leak: room assigned at check-in |
| `BookingChanges > 0` | 6,090 | 16.37% | 45.52% | Leak: counts changes after booking |
| `ReservationStatus` | – | 1:1 copy of label (0 rows mix labels) | – | Leak: it *is* the outcome |
| `TotalOfSpecialRequests > 0` | 19,098 | 21.30% | 55.56% | Uncertain: can be added later |
| `Country == PRT` | 18,301 | 65.68% | 26.81% | Uncertain: often confirmed at check-in |
| `DepositType == Non Refund` | 7,922 | 99.81% | 30.17% | Safe (known at booking), but an anomaly to report |
| `DaysInWaitingList > 0` | 2,178 | 70.48% | 40.41% | Safe: waiting happens *before* confirmation |

## 3. Engineered features (row-wise, from safe columns only)

`TotalNights`, `TotalGuests`, `ArrivalDayOfWeek`, `HasAgent`, `HasCompany`. They learn no statistics from the data, so creating them cannot leak information between splits.

## 4. Feature lists

**Shared block (regression + classification)**
- Numeric (15): `LeadTime`, `ArrivalDateDayOfMonth`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Children`, `Babies`, `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, `DaysInWaitingList`, `TotalNights`, `TotalGuests`, `HasAgent`, `HasCompany`
- Categorical (9): `ArrivalDateMonth`, `ArrivalDayOfWeek`, `Meal`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `DepositType`, `CustomerType`, `Agent`

| Task | Extra on top of shared block | Total |
|---|---|---|
| Regression (ADR) | `ArrivalDateYear` (mean ADR of paid bookings in train, free nights excluded: 88.5 → 105.4 → 119.2), `TotalOfSpecialRequests`*, `Country`* | 17 num + 10 cat |
| Classification (IsCanceled) | `ADR`, `TotalOfSpecialRequests`*, `Country`* | 17 num + 10 cat |
| Clustering | Own compact set: `LeadTime`, `TotalNights`, `TotalGuests`, `ADR`, `TotalOfSpecialRequests`* + `MarketSegment`, `CustomerType`, `IsReturning` (= `IsRepeatedGuest` or `PreviousBookingsNotCanceled` > 0, a 0/1 flag kept in the categorical block) | 5 num + 3 cat |

`DepositType` is deliberately left out of clustering: its `Non Refund` level cancels 99.8% of the time, so a cluster built on it would effectively be a cancellation group, the kind of answer-dependent grouping the specification warns about. It is shown only in the cluster profiles. Full reasoning and experiments: `reports/Clustering.md`.

\* Uncertain tier, removed with `get_feature_lists(task, strict=True)`.

Why clustering uses fewer columns: K-Means measures Euclidean distance, so many one-hot columns from high-cardinality fields (`Country`, `Agent`) would dominate the distances and hide the booking-behaviour structure.

`ArrivalDateYear` is used only for regression because ADR rises every year, while the cancellation rate does not depend on the year (44.4% / 40.0% / 43.0% in train). Also, 2015 and 2017 are partial years.

## 5. Leakage audit items

1. **Duplicates (resolved):** the split keeps identical bookings together, so 0 twin groups are shared across train, validation and test.
2. **Strict ablation (done for regression):** dropping both uncertain columns changes XGBoost CV RMSE from 14.356 to 14.485 (`outputs/regression/ablations/strict_features_ablation.csv`).
3. **Non Refund anomaly:** a 99.8% cancel rate for non-refundable deposits is counter-intuitive and is a known issue in this dataset. We keep the column, but it should be discussed in the report.

