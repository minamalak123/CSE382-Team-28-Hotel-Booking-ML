# Classification Analysis: IsCanceled

**Author:** Omar Ramy Salama (Team 28)
**Scope:** class balance, leakage audit, PCA/LDA, model comparison, ablations and interpretation for the
IsCanceled task. Model definitions, search spaces and tuning runs are documented in
`reports/classification_models.md`.

All numbers below come from the saved split (`artifacts/split_indices.csv`, seed 42) and the committed
Milestone 1 outputs. The test split is not used anywhere in this document except for the cancel rate
that was recorded once, when the split was created.

---

## 1. Class balance

### 1.1 Counts

After cleaning, 79,162 of the 79,330 raw bookings remain (168 impossible rows removed: zero guests,
ADR < 0 or ADR > 1000). The overall cancel rate is 41.7%.

| Split | Rows | Kept (0) | Canceled (1) | Canceled % |
|---|---:|---:|---:|---:|
| Train | 47,496 | 27,650 | 19,846 | 41.78% |
| Validation | 15,833 | 9,217 | 6,616 | 41.79% |
| Test | 15,833 | not inspected | not inspected | 41.79% (recorded at split time) |

Inside train, the five grouped stratified CV folds (`cv_folds`) each score on 9,498 to 9,500 rows with a
cancel rate between 41.78% and 41.79%, so every fold sees the same class mix.

The imbalance is **moderate**: 58 : 42, or 1.39 kept bookings per canceled booking. It is far from extreme
(fraud-style 1 : 100), but it is enough to make accuracy a misleading metric on its own.

### 1.2 Why accuracy alone misleads

The Milestone 1 dummy model always predicts the majority class (0 = kept). On validation:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Dummy (always "kept") | 0.5821 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.4179 |
| Logistic Regression (M1 baseline) | 0.8021 | 0.8159 | 0.6799 | 0.7417 | 0.8842 | 0.8659 |

Step by step for the dummy on validation (positive class = canceled):

- It never predicts "canceled", so TP = 0 and FP = 0. Every canceled booking is missed: FN = 6,616.
  Every kept booking is correct: TN = 9,217.
- Accuracy = (TP + TN) ⁄ N = (0 + 9,217) ⁄ 15,833 = 0.5821
- Recall = TP ⁄ (TP + FN) = 0 ⁄ 6,616 = 0
- Precision = TP ⁄ (TP + FP) = 0 ⁄ 0, which is undefined and reported as 0
- F1 = 0, because recall is 0

So the dummy is "58% accurate" while finding **none** of the cancellations, which is the only thing the
hotel wants from this model.

The opposite trivial model, always predicting "canceled", shows that F1 has its own floor:

- TP = 6,616, FP = 9,217, FN = 0
- Precision = 6,616 ⁄ 15,833 = 0.4179, Recall = 1
- F1 = 2 · P · R ⁄ (P + R) = (2 · 0.4179 · 1) ⁄ (0.4179 + 1) = 0.8358 ⁄ 1.4179 = 0.5895
- Accuracy = 0.4179

Therefore:

- A useful model must clearly beat **F1 ≈ 0.59**, not 0.
- **PR-AUC** must be read against the positive rate, **0.418**: a model that ranks bookings at random
  has an expected PR-AUC equal to the share of positives. ROC-AUC must be read against **0.5**.
- This is why every result table reports accuracy, precision, recall, F1, ROC-AUC, PR-AUC and the
  confusion matrix together (agreement v2), and why tuning and selection use F1 of class 1.

### 1.3 How the imbalance is handled

No rows are resampled. The imbalance is handled by the metric and inside each model's search space, so
tuning decides whether reweighting actually helps.

1. **Metric.** Tuning uses `scoring="f1"` (F1 of class 1, canceled). The tuned model with the
   highest validation F1 is selected.
2. **Class weights (Logistic Regression, Random Forest).** `class_weight ∈ {None, "balanced"}`.
   "balanced" gives each class the weight w_c = n ⁄ (k · n_c), with n = 47,496 rows and k = 2 classes:
   - w₀ = 47,496 ⁄ (2 · 27,650) = 0.8589
   - w₁ = 47,496 ⁄ (2 · 19,846) = 1.1966

   One canceled booking then counts 1.1966 ⁄ 0.8589 = 1.39 times as much as a kept one, and both
   classes carry the same total weight: 27,650 · 0.8589 ≈ 19,846 · 1.1966 ≈ 23,748 = n ⁄ 2.
   Inside CV the weights are recomputed from each fold's training rows. Because the folds are
   stratified, they are practically the same.
3. **XGBoost.** `scale_pos_weight` is searched. Its natural value is n₀ ⁄ n₁ = 27,650 ⁄ 19,846 = 1.3932,
   the same ratio as above.
4. **KNN.** scikit-learn's KNN has no class weighting. It relies on F1 scoring only.
   (`weights="distance"` changes how much near neighbours count, not how much each class counts.)
5. **Stratified grouped folds.** Every CV fold keeps the 41.8% cancel rate (section 1.1), so fold
   scores are not distorted by class shifts between folds.
6. **Decision threshold.** Fixed at 0.5, unless it is chosen from train-CV out-of-fold predictions.
   It is never chosen on validation or test.

**Why not SMOTE or undersampling.** The imbalance is moderate, and reweighting moves the decision
boundary the same way without inventing or throwing away bookings. Resampling would also have to run
inside every CV fold (an extra imbalanced-learn pipeline) to avoid building synthetic rows from
validation data. SMOTE also interpolates between one-hot category columns, which creates bookings that
cannot exist.

**Reproduce the counts:**

```
python -c "from pathlib import Path; from src.data.eda import CONFIG_PATH, load_config, load_h2; from src.data.split import clean_rows, load_split; c = load_config(CONFIG_PATH); d = clean_rows(load_h2(Path(c['paths']['raw_data'])), c['data']['max_valid_adr']); tr, va, _ = load_split(d); print(tr['IsCanceled'].value_counts().to_dict(), va['IsCanceled'].value_counts().to_dict())"
```

---

## 2. Leakage Audit: Classification (spec §16)

### 2.1 Prediction point

The prediction is made at **booking confirmation**, the moment the hotel confirms the reservation to the
customer (`reports/PredictionPoint.md`, `src/features/feature_lists.py`). A column may be a feature only
if its value is final at that moment. Anything written at check-in, during the stay or at cancellation
would not exist when a deployed model makes its prediction, so it is excluded.

### 2.2 Leakage risks for IsCanceled

All evidence below is measured on the **train split only** (47,496 rows, base cancel rate 41.78%) and comes
from `outputs/features/leakage_evidence.csv`, which matches a fresh run on the current saved split.

| Risk | Column(s) | Evidence on train | Decision |
|---|---|---|---|
| Direct copy of the label | `ReservationStatus` | "Canceled" (19,329) and "No-Show" (517) are always IsCanceled = 1; "Check-Out" (27,650) is always 0. 0 rows mix labels | Never used |
| Written after the outcome | `ReservationStatusDate` | Date the final status was set, so it exists only after cancellation or check-out | Never used |
| Recorded at arrival | `RequiredCarParkingSpaces` | 1,144 bookings with parking > 0: **0.00%** canceled, vs 42.82% otherwise | Never used |
| Set at check-in | `AssignedRoomType` | When it differs from the reserved room (4,224): 5.35% canceled, vs 45.34% | Never used |
| Counts future events | `BookingChanges` | Changes > 0 (6,090): 16.37% canceled, vs 45.52% | Never used |
| May be updated after booking | `TotalOfSpecialRequests` | Requests > 0 (19,098): 21.30% canceled, vs 55.56% | Kept ("uncertain"); removed in the strict ablation |
| Often confirmed only at check-in | `Country` | PRT (18,301): 65.68% canceled, vs 26.81% | Kept ("uncertain"); removed in the strict ablation |
| Dataset anomaly, not a timing leak | `DepositType` | "Non Refund" (7,922): **99.81%** canceled, vs 30.17% | Kept (agreed at booking); "without DepositType" ablation |
| Strong but legitimate | `DaysInWaitingList` | Waiting > 0 (2,178): 70.48% canceled, vs 40.41% | Kept: the waiting happens before confirmation |
| Indirect: duplicate bookings | all model inputs | 25,902 exact duplicate raw rows; 33,462 of 79,162 cleaned rows (42.3%) share identical model inputs with another row ("twins") | Split by twin group: **0** groups are shared by train/val, train/test or val/test |
| Redundant / mostly empty | `ArrivalDateWeekNumber`, `Company` | Week number repeats month + day; `Company` is about 95% missing | Dropped; `HasCompany` flag kept |

**Why the "perfect" columns are leaks, not good predictors.** A canceled booking never arrives, so it can
never get a parking space, an assigned room at check-in, or a check-out status. These columns are almost
perfect predictors only because they are written *after* the outcome.

**DepositType.** A non-refundable deposit should *discourage* cancellation, yet 99.8% of these bookings are
canceled. The deposit type is agreed when booking, so it is not a timing leak, but the pattern is a known
quirk of this dataset. Its effect is measured separately in the "without DepositType" ablation.

**Residual risk: ADR.** The agreed price is known at confirmation, so ADR is used as a classification
feature. However, the dataset article defines ADR as the sum of lodging transactions divided by the number
of staying nights, so the stored value can reflect later changes to the stay. It is kept and listed here as
a residual risk. The 629 train bookings with ADR = 0 (complimentary or house use) cancel only 10.0% of the
time, a property that is known at booking.

### 2.3 Why each used feature is known at confirmation

The classification model uses 27 columns (17 numeric + 10 categorical, `select_features(df, "classification")`):

| Group | Features | Known at confirmation because |
|---|---|---|
| Timing | `LeadTime` | Days between booking entry and planned arrival, fixed when the booking is entered |
| Planned arrival | `ArrivalDateMonth`, `ArrivalDateDayOfMonth`, `ArrivalDayOfWeek`* | The requested arrival date |
| Planned stay | `StaysInWeekendNights`, `StaysInWeekNights`, `TotalNights`* | The nights requested in the booking |
| Party | `Adults`, `Children`, `Babies`, `TotalGuests`* | Party size given when booking |
| Product | `Meal`, `ReservedRoomType` | Chosen when booking (`AssignedRoomType` is not used) |
| Sales context | `MarketSegment`, `DistributionChannel`, `CustomerType`, `Agent`, `HasAgent`*, `HasCompany`* | How and by whom the booking was made |
| Guest history | `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled` | Counts of bookings *before* this one |
| Terms | `DepositType`, `ADR` | Deposit policy and price agreed at booking (see 2.2 for both caveats) |
| Waiting list | `DaysInWaitingList` | Days spent waiting *before* confirmation |
| Uncertain | `TotalOfSpecialRequests`, `Country` | Usually given at booking but can be updated later; removed in the strict ablation |

\* Engineered row by row from booking-time columns. No statistics are learned, so creating them before
the split cannot leak information. `ArrivalDateYear` is not used for classification: it has no cancel
signal, and 2015 and 2017 are partial years.

### 2.4 How the stages are kept separate

| Stage | What is learned | Fitted on | How it is enforced |
|---|---|---|---|
| Cleaning (`clean_rows`) | Nothing: fixed row rules (zero guests, ADR < 0 or > 1000) | Each row on its own | Row-wise, so safe before the split |
| Feature engineering | Nothing: row-wise formulas | Each row on its own | `add_engineered_features` |
| Split | Twin groups and class balance | All rows, once, seed 42 | Saved to `artifacts/split_indices.csv`; `check_no_overlap` stops with an error if a twin group crosses splits |
| Preprocessing | Medians, means/SDs, one-hot categories (< 0.5% → "infrequent") | Train, and inside CV only each fold's fitting rows | Step `"prep"` of every model `Pipeline` (`make_model_pipeline`); val and test are only transformed |
| PCA / LDA | Components / discriminant (LDA uses labels) | Same as preprocessing | A pipeline step after `"prep"` (`make_reduced_pipeline`); the PCA variance table is fitted on train only |
| Tuning | Hyperparameters | Train only, 5 grouped stratified folds (`cv_folds`) | `RandomizedSearchCV(cv=cv_folds(train))`; validation is never passed to the search |
| Model selection | Which tuned model is deployed | Validation F1 | `selection_frozen.json` is written before any test use; threshold 0.5 unless chosen from train-CV out-of-fold predictions |
| Final evaluation | Nothing | Test, **once** | `final.py` runs only after `selection_frozen.json` exists; the selection never changes afterwards |

**Automated guards (re-run with `python -m pytest -q`):**

- `tests/test_feature_lists.py`: no leak or dropped column in any task's features, in default or strict mode;
  every one of the 31 source columns is audited.
- `tests/test_split.py`: no twin group crosses splits (fake and real data), and the overlap check catches an
  injected leak.
- `tests/test_dim_reduction.py`: LDA and PCA are fitted on train only and sit after preprocessing.
- `tests/test_classification.py`: the Milestone 1 baseline runs with a test split that raises an error if
  touched.
- `tests/test_classification_models_omar.py`: no leak column or the target reaches the Random Forest or KNN,
  and strict mode removes both uncertain columns.

**Reproduce the evidence (read-only, writes nothing):**

```
python -c "from pathlib import Path; from src.data.eda import CONFIG_PATH, load_config, load_h2; from src.data.split import clean_rows, load_split; from src.features.feature_lists import leakage_evidence; c = load_config(CONFIG_PATH); d = clean_rows(load_h2(Path(c['paths']['raw_data'])), c['data']['max_valid_adr']); tr, _, _ = load_split(d); print(leakage_evidence(tr).to_string(index=False))"
```

---

## 3. PCA and LDA (spec §9)

Source files: `outputs/dimred/pca_variance_classification.csv` (+ `.png`) and
`outputs/dimred/dimred_comparison_classification.csv`, produced by
`python -m src.evaluation.dimred_experiment --task classification` (`src/features/dim_reduction.py`).
Every reducer is fitted on **train only**, inside the model pipeline, after preprocessing.

### 3.1 PCA: explained variance and the number of components

PCA is applied to the prepared numeric representation: the 27 classification columns after median
imputation, standardisation and one-hot encoding, which gives **107 model columns**. Each principal
component j explains the share λⱼ ⁄ Σᵢ λᵢ of the total variance, where λ are the eigenvalues of the
train covariance matrix.

| Components kept | Cumulative variance (train) |
|---:|---:|
| 1 | 14.9% |
| 10 | 66.4% |
| 20 | 86.3% |
| 26 | 90.2% |
| **38** | **95.2%** |
| 107 (all) | 100% |

**Kept: 38 components (95% of train variance), 107 → 38 columns, a 64% reduction.**

Why 38:

- The variance is spread out. The first component explains only 14.9%, and there is no sharp elbow,
  because most columns are one-hot indicators that each carry a small, separate share of variance.
  An elbow rule would therefore cut too early and throw away real structure.
- The 95% rule keeps almost all of the information while removing about two thirds of the dimensions.
  Going from 90% (26 components) to 95% costs only 12 more components.
- The share is fixed **before** looking at any model score, so the choice is not tuned on validation.

### 3.2 Original vs PCA vs LDA (validation)

Both models use Milestone 1 settings: Logistic Regression with `max_iter=1000` and KNN with k = 15.
(The KNN baseline in `models/knn.py` uses k = 5, so these KNN numbers are not that baseline.)

| Model | Features | Inputs | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | original | 107 | 0.8021 | 0.8159 | 0.6799 | 0.7417 | 0.8842 | 0.8659 |
| Logistic Regression | PCA | 38 | 0.8014 | 0.8188 | 0.6737 | 0.7392 | 0.8775 | 0.8606 |
| Logistic Regression | LDA | 1 | 0.7998 | 0.8018 | 0.6920 | 0.7428 | 0.8837 | 0.8629 |
| KNN (k = 15) | original | 107 | 0.7997 | 0.8005 | 0.6936 | 0.7432 | 0.8669 | 0.8424 |
| KNN (k = 15) | PCA | 38 | 0.7971 | 0.7984 | 0.6883 | 0.7393 | 0.8610 | 0.8357 |
| KNN (k = 15) | LDA | 1 | 0.7810 | 0.7748 | 0.6708 | 0.7191 | 0.8630 | 0.8308 |
| LDA as a classifier | original | 107 | 0.7992 | 0.8417 | 0.6397 | 0.7269 | 0.8837 | 0.8629 |

Change in validation F1 compared with the original features:

| Model | PCA | LDA |
|---|---:|---:|
| Logistic Regression | 0.7392 − 0.7417 = **−0.0025** | 0.7428 − 0.7417 = **+0.0011** |
| KNN (k = 15) | 0.7393 − 0.7432 = **−0.0039** | 0.7191 − 0.7432 = **−0.0241** |

Reproducibility: re-running the experiment with the pinned versions (scikit-learn 1.9.1) reproduces the
Logistic Regression rows exactly. The KNN rows differ by at most 0.0004 in any metric, which comes from
library-level numeric differences in the nearest-neighbour search.

### 3.3 Interpretation

**PCA loses a little for both models.** PCA is *unsupervised*: it keeps the directions with the most
variance, not the directions that best separate canceled from kept bookings. The 4.8% of variance it
discards still holds some cancellation signal, so F1 drops by 0.0025 (Logistic Regression) and 0.0039
(KNN), and ROC-AUC drops by 0.0067 and 0.0059. The gain is a 64% smaller input. For KNN, prediction cost
O(q · n · p) falls in proportion to p (107 → 38), but at 47k rows the time saved is small.

**LDA keeps Logistic Regression's performance with a single number.** With 2 classes, LDA can produce at
most k − 1 = 1 discriminant direction. That one supervised direction holds almost all of the *linear*
separability: Logistic Regression on 1 LDA input matches the 107 original columns (F1 +0.0011,
ROC-AUC −0.0005). This is expected, because both are linear classifiers: the LDA direction is close to
the weight vector Logistic Regression would learn anyway.

**LDA hurts KNN the most (F1 −0.0241).** On one axis, "nearest neighbours" are just the bookings with the
closest LDA score, so KNN loses what makes it useful: noticing that a booking resembles others on a
*combination* of features in a non-linear way. It becomes a smoothed threshold on a linear score,
slightly worse than the linear model itself.

**LDA as a classifier** (F1 0.7269) reaches the same ranking quality as Logistic Regression
(ROC-AUC 0.8837) but chooses a more conservative cut-off: higher precision (0.8417), lower recall
(0.6397).

### 3.4 Decision and leakage safety

- **The final models use the original 107 columns, with no PCA or LDA.** No reducer improves F1 by more
  than 0.0011, and the tree models (Random Forest, XGBoost) need neither scaling nor projection: they
  choose informative columns themselves and lose interpretability on projected axes.
- **Leakage:** PCA and LDA are pipeline steps after `"prep"` (`make_reduced_pipeline`), so in every fit
  the scaler, encoder and reducer learn from the training rows only. LDA uses the labels, so fitting it
  outside the pipeline on more than the training rows would leak the target. `tests/test_dim_reduction.py`
  checks that both are fitted on train only.
