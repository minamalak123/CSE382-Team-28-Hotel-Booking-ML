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

---

## 4. Model comparison (spec §11, §12)

### 4.1 Protocol

Every model went through the same pipeline, so the comparison is fair:

- **Same data:** the saved twin-aware split (train 47,496 / val 15,833 rows), loaded by
  `load_classification_frames`, which also checks the split's integrity.
- **Same features and preprocessing:** the 27 classification columns, with imputation, scaling and one-hot
  encoding fitted inside each model's pipeline (`make_model_pipeline`).
- **Same folds:** the 5 grouped, stratified folds from `cv_folds(train)`, for both baseline CV and tuning.
- **Same metrics:** `evaluate.py` (accuracy, precision, recall, F1, ROC-AUC, PR-AUC), seed 42,
  scikit-learn 1.9.1 and XGBoost 3.2.0.
- **Baseline** = library defaults (Logistic Regression with `max_iter=1000`).
  **Tuned** = the search below, scored by F1 on train CV. The winner is refit on all of train and scored
  once on validation.
- **Five models.** Four are **selection** models: Logistic Regression, Decision Tree, Random Forest and
  KNN. XGBoost is a **bonus** model: it is tuned and reported like the others, but it is not eligible
  for selection (section 4.5).
- The test split is not used in this section.

Generated by `python -m src.classification.baseline`, `python -m src.classification.tune` and
`python -m src.classification.compare`. Full table: `outputs/classification/compare/model_comparison.csv`.

### 4.2 Baseline vs tuned results

| Model | Role | Config | CV F1 (mean ± SD) | Val accuracy | Val precision | Val recall | Val F1 | Val ROC-AUC | Val PR-AUC | Fit (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | selection | baseline | 0.7525 ± 0.0080 | 0.8021 | 0.8159 | 0.6799 | 0.7417 | 0.8842 | 0.8659 | 0.7 |
| Logistic Regression | selection | tuned | 0.7712 ± 0.0135 | 0.7985 | 0.7676 | 0.7427 | **0.7550** | 0.8845 | 0.8668 | 0.5 |
| Decision Tree | selection | baseline | 0.7543 ± 0.0072 | 0.7982 | 0.7680 | 0.7409 | 0.7542 | 0.7913 | 0.6795 | 0.7 |
| Decision Tree | selection | tuned | 0.7911 ± 0.0061 | 0.8172 | 0.7740 | 0.7946 | **0.7842** | 0.9040 | 0.8840 | 0.6 |
| Random Forest | selection | baseline | 0.7996 ± 0.0087 | 0.8487 | 0.8644 | 0.7567 | 0.8070 | 0.9308 | 0.9176 | 3.3 |
| Random Forest | selection | tuned | 0.8119 ± 0.0059 | 0.8518 | 0.8370 | 0.8012 | **0.8188** | 0.9354 | 0.9232 | 33.4 |
| KNN | selection | baseline | 0.7096 ± 0.0099 | 0.7863 | 0.7583 | 0.7174 | 0.7372 | 0.8426 | 0.7899 | 0.3 |
| KNN | selection | tuned | 0.7444 ± 0.0164 | 0.8159 | 0.8449 | 0.6852 | **0.7567** | 0.8882 | 0.8824 | 0.3 |
| XGBoost | bonus | baseline | 0.8009 ± 0.0058 | 0.8553 | 0.8630 | 0.7771 | 0.8178 | 0.9328 | 0.9203 | 1.0 |
| XGBoost | bonus | tuned | 0.8130 ± 0.0074 | 0.8528 | 0.8301 | 0.8144 | **0.8222** | 0.9340 | 0.9208 | 3.6 |

![Baseline vs tuned F1](../outputs/classification/compare/f1_baseline_vs_tuned.png)

Bars: CV F1 mean ± SD on train. Diamonds: validation F1. Dashed line: the F1 of always predicting
"canceled" (0.590, section 1.2). The selected model is in bold; the bonus model is labelled.

### 4.3 Hyperparameter search

| Model | Search | Settings × folds | Search time (s) | Best CV F1 | Best parameters |
|---|---|---:|---:|---:|---|
| Logistic Regression | grid | 12 × 5 | 12.5 | 0.7712 | `C=0.01`, `class_weight=balanced` |
| Decision Tree | grid | 80 × 5 | 39.3 | 0.7911 | `class_weight=balanced`, `max_depth=12`, `min_samples_leaf=20` |
| Random Forest | random | 25 × 5 | 224.0 | 0.8119 | `class_weight=balanced`, `max_depth=30`, `max_features=0.3`, `min_samples_leaf=2`, `min_samples_split=5`, `n_estimators=500` |
| KNN | grid | 24 × 5 | 179.2 | 0.7444 | `n_neighbors=75`, `p=1`, `weights=distance` |
| XGBoost | random | 30 × 5 | 48.9 | 0.8130 | `colsample_bytree=0.6`, `learning_rate=0.1`, `max_depth=8`, `min_child_weight=1`, `n_estimators=300`, `reg_lambda=1.0`, `scale_pos_weight=1.39`, `subsample=0.7` |

Search spaces and full rankings are stored in `outputs/classification/tuning/<model>_best.json` and
`<model>_cv_results.csv`. A space with at most `N_ITER` settings is searched in full (grid); otherwise
`N_ITER` settings are sampled (random search, seed 42). Search times were measured on two different
computers (Logistic Regression, Decision Tree and XGBoost on one, Random Forest and KNN on another), so
they are not directly comparable.

### 4.4 Findings

1. **Tuning improved every model.** CV F1 rose by +0.0121 (XGBoost) to +0.0368 (Decision Tree), and
   validation F1 by +0.0044 (XGBoost) to +0.0300 (Decision Tree). The models with the weakest defaults
   gained the most:
   - an unlimited-depth Decision Tree, which overfits (tuned: `max_depth=12`, `min_samples_leaf=20`)
   - KNN with k = 5 and uniform votes (tuned: k = 75, distance weights)
   - Logistic Regression without class weights
2. **Every model that offers class weighting chose it.** Logistic Regression, Decision Tree and Random
   Forest picked `class_weight="balanced"`, and XGBoost picked `scale_pos_weight=1.39`. Validation recall
   rose for all four:
   - Logistic Regression: 0.6799 → 0.7427
   - Decision Tree: 0.7409 → 0.7946
   - Random Forest: 0.7567 → 0.8012
   - XGBoost: 0.7771 → 0.8144

   Precision fell for Logistic Regression (0.8159 → 0.7676), Random Forest (0.8644 → 0.8370) and XGBoost
   (0.8630 → 0.8301). These three traded a few false alarms for more detected cancellations, which is the
   reweighting from section 1.3 at work. The Decision Tree improved on both (precision 0.7680 → 0.7740),
   because its depth and leaf-size limits also removed the overfitting of the unlimited baseline tree.
   KNN, which cannot reweight classes, moved the other way: precision 0.7583 → 0.8449, recall
   0.7174 → 0.6852.
3. **Accuracy and F1 can disagree.** Tuned XGBoost has a slightly *lower* validation accuracy than its
   baseline (0.8528 vs 0.8553) but a higher F1 (0.8222 vs 0.8178). This is exactly why accuracy is not
   the tuning metric (section 1.2).
4. **Random Forest is the clear winner among the selection models.** Its validation F1 (0.8188) is
   0.0346 above the next selection model, the Decision Tree (0.7842). That gap is several times larger
   than either model's CV SD (0.0059 and 0.0061). It also has the highest validation ROC-AUC (0.9354) and
   PR-AUC (0.9232) of all five models, and the most stable CV score (SD 0.0059).
5. **A forest beats a single tree by about 0.02.** Averaging 500 decorrelated trees raises CV F1 from
   0.7911 (tuned Decision Tree) to 0.8119 (+0.0208). The cost is fit time (33.4 s vs 0.6 s) and the loss
   of a single readable tree.
6. **The linear model plateaus** at a tuned CV F1 of 0.7712, about 0.04 below the forest. A single linear
   boundary on one-hot and scaled columns cannot represent the non-linear effects and interactions that
   tree models pick up. Its tuned `C = 0.01` is strong regularisation, which means extra flexibility did
   not help it.
7. **KNN is the weakest selection model even after tuning** (validation F1 0.7567). In a trial search,
   its best k was 51, the top of the original range [5, 11, 21, 31, 51]. The range was widened to
   [11, 21, 31, 51, 75, 101] before the official run, and the best k = 75 now lies inside the range.
8. **Boundary values to note.** Random Forest chose the largest value offered for `n_estimators` (500)
   and for `max_features` (0.3). More trees only reduce variance, with diminishing returns. A larger
   `max_features` (for example 0.5) is a possible extension that was not searched.

### 4.5 Model selection and the order of events

**Rule:** the tuned **selection** model with the highest validation F1. Ties go to the higher CV F1,
then the shorter fit time. The decision is made from train CV and validation only, before any use of the
test set (`src/classification/select.py`).

**Selected: tuned Random Forest**, with validation F1 0.8188, CV F1 0.8119 ± 0.0059 and decision
threshold 0.5. It was frozen in `outputs/classification/final/selection_frozen.json`
(`frozen_at` 2026-12-15T18:46:02).

**The order of events, for transparency:**

1. All models were tuned and scored on validation. At that point the tuned XGBoost had the highest
   validation F1 of all models (0.8222, 0.0034 above Random Forest).
2. The team then decided that the deployed model must be one that every member can fully explain. So
   XGBoost became a **bonus** model, never eligible for selection, and a Decision Tree was added as a
   fourth selection model. The ensemble requirement (spec §11) is met by Random Forest.
3. The selection was frozen among the four selection models. The test set had not been used at any
   point before this.

So this eligibility decision was taken **after** the validation scores were known. It does not touch
the test set, and it costs little in quality: the 0.0034 gap between XGBoost and Random Forest is smaller
than either model's CV fold SD (0.0074 and 0.0059). XGBoost's results stay visible in every table, and the
single final test run reports all five models, so the choice can be checked (section 7).

---

## 5. Feature ablations

### 5.1 Setup

Each **tuned** model (its `best_params`) is re-scored on the same 5 train folds with four feature sets:

- **default:** all 27 columns
- **strict:** without the two "uncertain" columns from the leakage audit (`Country`,
  `TotalOfSpecialRequests`), using `build(seed, strict=True)`
- **no_deposit:** without `DepositType` (the 99.8% "Non Refund" anomaly), removed from the pipeline's
  column list with `set_params` inside `ablations.py`
- **strict_no_deposit:** without all three questionable columns (`Country`, `TotalOfSpecialRequests` and
  `DepositType`): the strict pipeline with `DepositType` also removed

Because every feature set uses the same folds, each drop is also computed **per fold**:
Δ = F1(feature set) − F1(default). The table reports the mean and SD of these 5 paired differences.
Validation and test are not used. As a consistency check, the `default` rows reproduce the CV F1
recorded by the tuning runs exactly (absolute difference 0.0000 for all five models).

Generated by `python -m src.classification.ablations`. Full table:
`outputs/classification/ablations/ablation_results.csv`.

### 5.2 Results

| Model | Feature set | Raw columns | CV F1 (mean ± SD) | Δ F1 vs default (paired SD) | CV recall | CV ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | default | 27 | 0.7712 ± 0.0135 | — | 0.7598 | 0.8894 |
| Logistic Regression | strict | 25 | 0.7126 ± 0.0089 | -0.0585 (0.0104) | 0.6597 | 0.8362 |
| Logistic Regression | no_deposit | 26 | 0.7618 ± 0.0150 | -0.0094 (0.0133) | 0.7800 | 0.8792 |
| Logistic Regression | strict_no_deposit | 24 | 0.6873 ± 0.0113 | -0.0838 (0.0132) | 0.6850 | 0.8097 |
| Decision Tree | default | 27 | 0.7911 ± 0.0061 | — | 0.7900 | 0.9046 |
| Decision Tree | strict | 25 | 0.7153 ± 0.0062 | -0.0758 (0.0118) | 0.7223 | 0.8365 |
| Decision Tree | no_deposit | 26 | 0.7766 ± 0.0127 | -0.0145 (0.0116) | 0.7912 | 0.8950 |
| Decision Tree | strict_no_deposit | 24 | 0.6986 ± 0.0082 | -0.0925 (0.0127) | 0.7538 | 0.8162 |
| XGBoost | default | 27 | 0.8130 ± 0.0074 | — | 0.8048 | 0.9275 |
| XGBoost | strict | 25 | 0.7232 ± 0.0099 | -0.0899 (0.0148) | 0.7049 | 0.8558 |
| XGBoost | no_deposit | 26 | 0.8008 ± 0.0105 | -0.0122 (0.0137) | 0.7906 | 0.9235 |
| XGBoost | strict_no_deposit | 24 | 0.7042 ± 0.0151 | -0.1088 (0.0188) | 0.6850 | 0.8417 |
| Random Forest | default | 27 | 0.8119 ± 0.0059 | — | 0.7927 | 0.9285 |
| Random Forest | strict | 25 | 0.7258 ± 0.0070 | -0.0861 (0.0108) | 0.6949 | 0.8564 |
| Random Forest | no_deposit | 26 | 0.8032 ± 0.0075 | -0.0087 (0.0095) | 0.7833 | 0.9231 |
| Random Forest | strict_no_deposit | 24 | 0.6982 ± 0.0155 | -0.1138 (0.0199) | 0.6620 | 0.8354 |
| KNN | default | 27 | 0.7444 ± 0.0164 | — | 0.6690 | 0.8748 |
| KNN | strict | 25 | 0.6548 ± 0.0235 | -0.0896 (0.0077) | 0.5559 | 0.8102 |
| KNN | no_deposit | 26 | 0.7328 ± 0.0114 | -0.0116 (0.0103) | 0.6756 | 0.8626 |
| KNN | strict_no_deposit | 24 | 0.6226 ± 0.0132 | -0.1219 (0.0081) | 0.5279 | 0.7819 |

![Feature ablations](../outputs/classification/ablations/ablation_f1_delta.png)

### 5.3 Findings

1. **The two uncertain columns carry a large share of the signal.** Removing `Country` and
   `TotalOfSpecialRequests` lowers CV F1 by 0.0585 (Logistic Regression) to 0.0899 (XGBoost). That is
   5.6 to 11.6 times the paired fold SD, so it is a real effect, not noise. Most of the loss is recall:
   - Random Forest: 0.7927 → 0.6949
   - XGBoost: 0.8048 → 0.7049
   - KNN: 0.6690 → 0.5559

   These columns mostly help the models *find* cancellations. This matches the leakage evidence: PRT
   bookings cancel 65.7% of the time, and bookings with no special requests cancel 55.6% of the time.
2. **What this means for deployment.** If `Country` and the number of special requests are not reliably
   final at booking confirmation, the honest expected performance lies **between** the strict and
   default results. For the selected Random Forest, that is a CV F1 of 0.7258 (strict) to 0.8119
   (default). If `DepositType` cannot be trusted either, the worst case is 0.6982 (strict_no_deposit),
   still well above the 0.5895 of always predicting "canceled" (section 1.2). The default model is kept
   as the main result because these columns are usually given when booking, but this range is the main
   caveat of the classification results.
3. **DepositType alone barely matters.** Removing only `DepositType` lowers CV F1 by 0.0087 to 0.0145,
   about 0.7 to 1.3 times the paired fold SD, so the drop is hard to separate from noise. Despite the
   "Non Refund" anomaly, the models do not depend on this column when the others are present: the same
   information is largely available from other booking-time columns (see section 6.4).
4. **Removing all three hurts more than the two separate drops added together.** For every model, the
   strict_no_deposit drop is larger than the strict drop plus the no_deposit drop:

   | Model | Strict | No_deposit | Sum | Strict_no_deposit | Extra loss |
   |---|---:|---:|---:|---:|---:|
   | Logistic Regression | -0.0585 | -0.0094 | -0.0679 | -0.0838 | -0.0159 |
   | Decision Tree | -0.0758 | -0.0145 | -0.0903 | -0.0925 | -0.0022 |
   | XGBoost | -0.0899 | -0.0122 | -0.1021 | -0.1088 | -0.0067 |
   | Random Forest | -0.0861 | -0.0087 | -0.0948 | -0.1138 | -0.0190 |
   | KNN | -0.0896 | -0.0116 | -0.1012 | -0.1219 | -0.0207 |

   The columns partly back each other up. For the Random Forest, removing `DepositType` costs only
   0.0087 while `Country` and `TotalOfSpecialRequests` are present, but 0.0277 (0.1138 − 0.0861) once
   they are already gone. The full drop is 5.7 times its paired SD (0.0199), so it is a real effect.
5. **Without all three columns, the selection models are practically tied.** XGBoost (bonus) keeps the
   highest CV F1 (0.7042). The Decision Tree (0.6986) and Random Forest (0.6982) differ by 0.0004, far
   below their fold SDs (0.0082 and 0.0155), so the forest's lead over the single tree depends partly on
   these columns. KNN falls the most (−0.1219, to 0.6226), again mostly through recall (0.6690 → 0.5279).

---

## 6. Interpretation of the selected model (Random Forest)

### 6.1 Setup

The selected model is rebuilt from `tuning/random_forest_best.json` and fit on train, then explained on
**validation** only. Rebuilt this way, its validation F1 is 0.8188, identical to the frozen selection.
For contrast, the tuned Logistic Regression is rebuilt the same way, to read its coefficients.

Generated by `python -m src.classification.interpretation`. Files: `outputs/classification/interpretation/`.

### 6.2 Permutation importance

For each of the 27 raw columns, the validation values are shuffled 5 times (seed 42) while the model stays
fixed, and the average drop in F1 is recorded. Because the shuffling happens *before* preprocessing, a
categorical column counts as one feature, with all its one-hot columns together.

| Rank | Raw column | F1 drop when shuffled (mean ± SD, 5 repeats) |
|---:|---|---:|
| 1 | Country | 0.1082 ± 0.0025 |
| 2 | Agent | 0.1041 ± 0.0028 |
| 3 | TotalOfSpecialRequests | 0.0714 ± 0.0024 |
| 4 | DepositType | 0.0703 ± 0.0021 |
| 5 | LeadTime | 0.0496 ± 0.0029 |
| 6 | MarketSegment | 0.0359 ± 0.0019 |
| 7 | CustomerType | 0.0352 ± 0.0012 |
| 8 | PreviousCancellations | 0.0240 ± 0.0007 |
| 9 | ArrivalDateMonth | 0.0109 ± 0.0010 |
| 10 | ADR | 0.0108 ± 0.0016 |

![Permutation importance](../outputs/classification/interpretation/permutation_importance.png)

Four columns dominate. Shuffling `Country` (0.108) or `Agent` (0.104) costs the most F1, followed by
`TotalOfSpecialRequests` (0.071) and `DepositType` (0.070). `LeadTime` (0.050) and the sales-context
columns `MarketSegment` and `CustomerType` (about 0.035 each) come next. Arrival dates, ADR, party size,
meal and stay length each cost 0.011 or less. The SDs over the 5 repeats are small (at most 0.003), so the
ranking is stable.

### 6.3 Logistic Regression coefficients

Coefficients are in log-odds per unit of the scaled numeric column, or per one-hot indicator.
Positive values raise the odds of cancellation.

| Rank | Encoded column | Coefficient | Effect |
|---:|---|---:|---|
| 1 | `cat__DepositType_No Deposit` | -1.568 | lowers cancellation odds |
| 2 | `cat__DepositType_Non Refund` | +1.521 | raises cancellation odds |
| 3 | `cat__Country_PRT` | +1.484 | raises cancellation odds |
| 4 | `cat__Agent_9` | +1.364 | raises cancellation odds |
| 5 | `num__PreviousCancellations` | +0.696 | raises cancellation odds |
| 6 | `num__TotalOfSpecialRequests` | -0.659 | lowers cancellation odds |
| 7 | `cat__Country_DEU` | -0.637 | lowers cancellation odds |
| 8 | `cat__Agent_28` | -0.594 | lowers cancellation odds |
| 9 | `num__LeadTime` | +0.565 | raises cancellation odds |
| 10 | `cat__CustomerType_Transient` | +0.549 | raises cancellation odds |

![Logistic Regression coefficients](../outputs/classification/interpretation/logreg_coefficients.png)

The linear model points the same way as the forest's importances:

- Deposit type is the strongest signal: "No Deposit" lowers the odds (−1.568) and "Non Refund" raises them
  (+1.521).
- Portugal (`Country_PRT`, +1.484) and agent 9 (+1.364) raise the odds.
- Previous cancellations (+0.696) and a longer lead time (+0.565) raise the odds.
- More special requests lower the odds (−0.659).

The forest's top four columns (country, agent, special requests, deposit type) all appear among the
regression's six largest coefficients.

### 6.4 Importance is not necessity

Permutation importance and the ablations (section 5) answer different questions:

- **Permutation:** "how much does *this trained model* rely on the column?"
- **Ablation:** "how much worse is the *best model we can train without* the column?"

The two agree for `Country` and `TotalOfSpecialRequests`: both are heavily used (0.108 and 0.071), and
removing both costs 0.0861 F1 even after retraining. They disagree for `DepositType`: shuffling it costs
0.070, but removing it and retraining costs only 0.0087. The forest learned to use the deposit type, but
when only this column is removed, correlated columns (such as the agent and the market segment, which decide
which rates are sold as non-refundable) carry almost the same information. Part of that backup also comes
from the two uncertain columns: once `Country` and `TotalOfSpecialRequests` are removed as well, dropping
`DepositType` costs 0.0277 F1 instead of 0.0087 (section 5.3, finding 4).

### 6.5 Where the model is wrong

The validation error rate is 14.8% overall. Groups with fewer than 30 validation rows (one "Undefined"
market segment and one "Refundable" deposit) are kept in `error_by_group.csv` but left out of the table
and the chart.

| Grouping | Group | Rows | True cancel rate | Error rate | False positives | False negatives |
|---|---|---:|---:|---:|---:|---:|
| MarketSegment | Online TA | 7,659 | 38.3% | 22.1% | 798 | 895 |
| MarketSegment | Offline TA/TO | 3,307 | 38.5% | 8.4% | 177 | 102 |
| MarketSegment | Groups | 2,837 | 73.7% | 4.4% | 21 | 103 |
| MarketSegment | Direct | 1,282 | 17.5% | 14.5% | 28 | 158 |
| MarketSegment | Corporate | 579 | 11.7% | 7.8% | 6 | 39 |
| MarketSegment | Complementary | 122 | 11.5% | 10.7% | 0 | 13 |
| MarketSegment | Aviation | 46 | 21.7% | 13.0% | 2 | 4 |
| DepositType | No Deposit | 13,393 | 31.2% | 17.5% | 1,030 | 1,315 |
| DepositType | Non Refund | 2,439 | 99.9% | 0.1% | 2 | 0 |
| CustomerType | Transient | 11,735 | 45.3% | 16.7% | 885 | 1,073 |
| CustomerType | Transient-Party | 3,528 | 29.8% | 10.2% | 140 | 221 |
| CustomerType | Contract | 504 | 49.2% | 4.8% | 6 | 18 |
| CustomerType | Group | 66 | 7.6% | 6.1% | 1 | 3 |
| LeadTimeBin | 0-7 | 2,203 | 11.0% | 9.2% | 21 | 182 |
| LeadTimeBin | 8-30 | 2,513 | 31.4% | 19.2% | 158 | 324 |
| LeadTimeBin | 31-90 | 4,530 | 46.0% | 15.8% | 332 | 383 |
| LeadTimeBin | 91-180 | 3,314 | 42.2% | 18.3% | 311 | 295 |
| LeadTimeBin | 181-365 | 2,647 | 61.8% | 12.8% | 210 | 128 |
| LeadTimeBin | >365 | 626 | 74.4% | 0.5% | 0 | 3 |

![Error rate by group](../outputs/classification/interpretation/error_by_group.png)

- **Most errors come from flexible, transient bookings.**
  - Online travel agents: 22.1% error on the largest segment (7,659 rows)
  - "No Deposit" bookings: 17.5%
  - Transient customers: 16.7%
  - Lead times of 8–30 days (19.2%) and 91–180 days (18.3%)

  These are bookings whose true cancel rate lies near the middle (31–46%), so they are genuinely hard to
  call.
- **Errors are balanced between the two kinds.** For "No Deposit" bookings the model makes 1,030 false
  positives and 1,315 false negatives, so it does not systematically over- or under-predict cancellations.
- **Almost no errors where the data is nearly deterministic:**
  - "Non Refund" deposits: 0.1% error (true cancel rate 99.9%)
  - Lead times over a year: 0.5% error (74.4% cancel)
  - Group bookings: 4.4% error

### 6.6 Implications

- **The two uncertain columns matter most.** The model's strongest drivers include `Country` and
  `TotalOfSpecialRequests`. Before deployment, the hotel should confirm that both are final at booking
  confirmation. Otherwise, the strict results (section 5) are the honest estimate, and the
  strict_no_deposit results if `DepositType` is also in doubt.
- **The DepositType quirk is learned but replaceable.** The near-perfect accuracy on "Non Refund"
  bookings reflects a pattern specific to this dataset. If the hotel's deposit policy or the way it
  records deposits changes, this part of the model would need retraining. Section 6.4 shows that
  retraining without the column costs little, as long as `Country` and `TotalOfSpecialRequests` are
  still available (section 5.3, finding 4).
- **Errors concentrate in online, flexible bookings with no deposit.** That is where extra booking-time
  information (for example, payment method or how many times the booking page was viewed) would help
  most. These columns are not in the dataset.

---

## 7. Final test results (one run)

After the selection was frozen, `src/classification/final.py` scored all five tuned models on the test
split **once**. Each model was rebuilt from its `best_params` and fit on train, and the decision threshold
was 0.5. `outputs/classification/final/test_runs_log.csv` records a single run (2026-12-15T19:21:04,
not forced), and `final.py` refuses to run again once `test_results.csv` exists. Full results, ROC and PR
curves, and confusion matrices: `outputs/classification/final/`.

| Model | Role | CV F1 (mean ± SD) | Val F1 | **Test F1** | Test − val | Test accuracy | Test precision | Test recall | Test ROC-AUC | Test PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | **selected** | 0.8119 ± 0.0059 | 0.8188 | **0.8031** | -0.0157 | 0.8377 | 0.8146 | 0.7919 | 0.9267 | 0.9144 |
| Decision Tree | selection | 0.7911 ± 0.0061 | 0.7842 | **0.7821** | -0.0021 | 0.8146 | 0.7686 | 0.7959 | 0.9055 | 0.8861 |
| Logistic Regression | selection | 0.7712 ± 0.0135 | 0.7550 | **0.7544** | -0.0006 | 0.7979 | 0.7663 | 0.7429 | 0.8855 | 0.8679 |
| KNN | selection | 0.7444 ± 0.0164 | 0.7567 | **0.7416** | -0.0151 | 0.8038 | 0.8248 | 0.6737 | 0.8776 | 0.8678 |
| XGBoost | bonus | 0.8130 ± 0.0074 | 0.8222 | **0.8067** | -0.0155 | 0.8370 | 0.7995 | 0.8141 | 0.9242 | 0.9115 |

**Findings:**

1. **The selected Random Forest scores F1 0.8031 on test**, with accuracy 0.8377, precision 0.8146 and
   recall 0.7919. It has the highest test ROC-AUC (0.9267) and PR-AUC (0.9144) of all five models.
2. **The selection holds on unseen data.** Random Forest is still the best selection model on test,
   0.0210 F1 ahead of the Decision Tree (0.8031 vs 0.7821). The top two keep their order. Logistic
   Regression and KNN, which were only 0.0017 apart on validation, swap third and fourth place.
3. **Validation was slightly optimistic for the selected model.** Its test F1 is 0.0157 below its
   validation F1, and 1.5 fold-SDs below its CV mean. This is expected: picking the model with the best
   validation score also picks some validation luck ("winner's curse"). The CV mean (0.8119 ± 0.0059)
   was the more reliable estimate. Logistic Regression and the Decision Tree, which did not win, moved
   by only −0.0006 and −0.0021.
4. **No sign of leakage or overfitting.** Every model's test F1 lies within 1.5 fold-SDs of its CV mean,
   and all models lose a similar, small amount. A leak would show up instead as test scores far above
   anything seen in CV.
5. **The bonus XGBoost** scores test F1 0.8067, 0.0036 above Random Forest. That is the same small gap as
   on validation (0.0034), which confirms that the two ensembles are practically tied (section 4.5).
