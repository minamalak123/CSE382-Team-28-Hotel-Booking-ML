import time

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_validate

# sklearn reports errors as negative numbers; every function below turns them positive.
SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}


def regression_metrics(y, p) -> dict:
    """MAE, MSE, RMSE and R2 (all errors positive). An empty group gives blanks."""
    if len(y) == 0:
        return {"MAE": np.nan, "MSE": np.nan, "RMSE": np.nan, "R2": np.nan}
    mse = float(mean_squared_error(y, p))
    return {"MAE": float(mean_absolute_error(y, p)), "MSE": mse, "RMSE": mse ** 0.5,
            "R2": float(r2_score(y, p)) if len(y) > 1 else np.nan}


def with_prefix(prefix: str, metrics: dict) -> dict:
    """{"RMSE": 14.2} -> {"val_RMSE": 14.2}, for report columns."""
    return {f"{prefix}_{k}": v for k, v in metrics.items()}


def fold_summary(scores) -> dict:
    """Mean, sample SD (ddof=1) and standard error of the per-fold scores."""
    if len(scores) < 2:
        raise ValueError(f"need at least 2 fold scores, got {len(scores)}")
    sd = float(np.std(scores, ddof=1))
    return {"mean": float(np.mean(scores)), "sd": sd, "se": sd / len(scores) ** 0.5}


def time_fit_predict(model, X_fit, y_fit, X_pred):
    """Fit, then predict; returns the model, predictions, fit seconds and ms per 1000 rows."""
    start = time.perf_counter()
    model.fit(X_fit, y_fit)
    fitted = time.perf_counter()
    pred = model.predict(X_pred)
    done = time.perf_counter()
    return model, pred, fitted - start, (done - fitted) * 1000 / len(X_pred) * 1000


def cv_scores(pipe, X, y, folds) -> dict:
    """Fresh CV on the given folds (preprocessing refit inside every fold), errors positive."""
    r = cross_validate(pipe, X, y, cv=folds, scoring=SCORING, return_train_score=True,
                       error_score="raise")
    return {"rmse": -r["test_rmse"], "mae": -r["test_mae"], "r2": r["test_r2"],
            "gap": float(100 * (r["train_r2"].mean() - r["test_r2"].mean())),
            "fit_seconds": float(r["fit_time"].mean())}


def saved_scores(record: dict) -> dict:
    """The same dict as cv_scores, read from one candidate record saved by tune.py."""
    cv = record["best_cv"]
    return {"rmse": np.array(cv["rmse"]["folds"]), "mae": np.array(cv["mae"]["folds"]),
            "r2": np.array(cv["r2"]["folds"]), "gap": float(record["r2_gap_percentage_points"]),
            "fit_seconds": float(record["mean_cv_fit_seconds"])}


def cv_columns(scores: dict) -> dict:
    """Report columns for CV results: mean/SD/SE per metric, the R2 gap and the fold RMSEs."""
    out = {}
    for metric in ("rmse", "mae", "r2"):
        out.update({f"cv_{metric.upper()}_{k}": v for k, v in fold_summary(scores[metric]).items()})
    out["r2_gap_percentage_points"] = scores["gap"]
    out["cv_fit_seconds"] = scores["fit_seconds"]
    out.update({f"cv_rmse_fold{k}": float(v) for k, v in enumerate(scores["rmse"])})
    return out

