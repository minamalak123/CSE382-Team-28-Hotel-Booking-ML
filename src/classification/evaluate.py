import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only, so it works without a screen
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             average_precision_score, f1_score, make_scorer,
                             precision_score, recall_score, roc_auc_score)

METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")
CLASS_LABELS = [0, 1]
CLASS_NAMES = ["Kept (0)", "Canceled (1)"]

# Same 6 metrics as scikit-learn scorers (for cross_validate / searches).
# precision uses zero_division=0, exactly like classification_metrics below.
# "average_precision" is scikit-learn's name for PR-AUC.
CV_SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def classification_metrics(y_true, y_pred, y_prob) -> dict[str, float]:
    """Return the 6 metrics as plain floats (JSON-safe).

    y_pred = hard labels (0/1) -> accuracy, precision, recall, F1.
    y_prob = P(canceled)       -> ROC-AUC and PR-AUC (they need a ranking, not labels)."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
    }


def fold_summary(scores) -> dict[str, float]:
    """Mean, sample standard deviation (ddof=1) and standard error of k fold scores.

    se = sd / sqrt(k): how uncertain the MEAN is, not one fold."""
    values = np.asarray(scores, dtype=float)
    k = len(values)
    if k < 2:
        raise ValueError(f"fold_summary needs at least 2 scores, got {k}")
    sd = float(values.std(ddof=1))
    return {"mean": float(values.mean()), "sd": sd, "se": sd / math.sqrt(k)}


def save_confusion_matrix(y_true, y_pred, title: str, path: Path) -> Path:
    """Save a 2x2 confusion matrix (counts) as a PNG and return its path.

    labels=[0, 1] keeps the layout fixed even if a model never predicts one class."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=CLASS_LABELS, display_labels=CLASS_NAMES,
        cmap="Blues", values_format="d", ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)                       # free memory when many plots are made
    return path


def main() -> None:
    """Self-check on real data (train + val only): the new helpers must reproduce the
    committed Milestone 1 val scores of logistic regression (outputs/classification/baseline_val.csv)."""
    import pandas as pd
    from sklearn.linear_model import LogisticRegression

    from src.classification.data import load_classification_frames
    from src.data.eda import CONFIG_PATH, load_config
    from src.features.feature_lists import select_features
    from src.features.preprocess import make_model_pipeline

    cfg = load_config(CONFIG_PATH)
    train, val, _ = load_classification_frames(cfg)            # test stays locked
    X_tr, y_tr = select_features(train, "classification")
    X_va, y_va = select_features(val, "classification")
    model = LogisticRegression(max_iter=1000, random_state=cfg["project"]["random_seed"])
    pipe = make_model_pipeline("classification", model).fit(X_tr, y_tr)

    new = classification_metrics(y_va, pipe.predict(X_va), pipe.predict_proba(X_va)[:, 1])
    old = pd.read_csv("outputs/classification/baseline_val.csv").set_index("model")
    old = old.loc["logistic_regression"]
    for m in METRICS:
        same = abs(round(new[m], 4) - old[f"val_{m}"]) <= 1e-4
        print(f"val_{m:9s} new={new[m]:.4f}  M1={old[f'val_{m}']:.4f}  {'OK' if same else 'DIFFERENT'}")
    print("fold_summary([0.70, 0.72, 0.74, 0.76, 0.78]) =", fold_summary([0.70, 0.72, 0.74, 0.76, 0.78]))


if __name__ == "__main__":
    main()