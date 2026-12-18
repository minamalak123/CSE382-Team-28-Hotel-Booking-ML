# Saved PCA / LDA Pipelines (Classification)

The spec (section 5) asks for the fitted dimensionality-reduction objects to be saved and available
locally during the discussion. `src/evaluation/save_dimred_models.py` saves the five classification
pipelines from the PCA/LDA comparison (`src/evaluation/dimred_experiment.py`), with the same model
settings, each fitted on the **train split only**.

| File (in `artifacts/dimred/classification/`) | Steps | Model inputs |
|---|---|---:|
| `logistic_regression_pca.joblib` | prep → PCA (95% variance) → Logistic Regression | 38 |
| `logistic_regression_lda.joblib` | prep → LDA (1 axis) → Logistic Regression | 1 |
| `knn_pca.joblib` | prep → PCA (95% variance) → KNN (k = 15) | 38 |
| `knn_lda.joblib` | prep → LDA (1 axis) → KNN (k = 15) | 1 |
| `lda_classifier.joblib` | prep → LDA used as the classifier | 107 |

`manifest.json` in the same folder records the scikit-learn version, the validation F1 of each
pipeline and a fingerprint of its validation predictions.

## Commands (from the project root)

Regenerate the five files (about 20 seconds):

```
python -m src.evaluation.save_dimred_models
```

Check the saved files without retraining (loads each file with `joblib.load()`, predicts on
validation and compares with the manifest):

```
python -m src.evaluation.save_dimred_models --check
```

Use one in Python:

```
import joblib
pipe = joblib.load("artifacts/dimred/classification/knn_pca.joblib")
pipe.predict(X)   # X = the 27 classification columns from select_features(df, "classification")
```

## Notes

- The `.joblib` files are git-ignored (`artifacts/*`, `*.joblib`) and are not part of the submission ZIP.
  Run the first command once before the discussion.
- Load them with the pinned scikit-learn 1.9.1. `--check` stops with an error if the version differs.
- Each pipeline is checked right after saving: the reloaded copy must give the same predictions and
  probabilities as the fitted one.
- The final classification model (tuned Random Forest) is not affected.
- Tests: `python -m pytest -q tests/test_save_dimred_models.py`
