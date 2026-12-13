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
