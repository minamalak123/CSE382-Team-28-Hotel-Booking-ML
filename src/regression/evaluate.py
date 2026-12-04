import time

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y, p) -> dict:
    mse = float(mean_squared_error(y, p))
    return {"MAE": float(mean_absolute_error(y, p)), "MSE": mse,
            "RMSE": mse ** 0.5,
            "R2": float(r2_score(y, p)) if len(y) > 1 else np.nan}   


def subgroup_metrics(y, p) -> dict:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    out = {}
    for name, rows, keys in (("all", y == y, ("MAE", "MSE", "RMSE", "R2")),
                             ("zero", y == 0, ("MAE", "RMSE")),   
                             ("positive", y > 0, ("MAE", "RMSE", "R2"))):
        n = int(rows.sum())
        m = regression_metrics(y[rows], p[rows]) if n else {}
        out[name] = {"n": n, **{k: m.get(k, np.nan) for k in keys}}
    out["zero"]["mean_pred"] = float(p[y == 0].mean()) if out["zero"]["n"] else np.nan
    return out


def fold_summary(scores) -> dict:
    if len(scores) < 2:
        raise ValueError(f"need at least 2 fold scores, got {len(scores)}")
    sd = float(np.std(scores, ddof=1))
    return {"mean": float(np.mean(scores)), "sd": sd, "se": sd / len(scores) ** 0.5}


def time_fit_predict(model, X_fit, y_fit, X_pred):
    start = time.perf_counter()
    model.fit(X_fit, y_fit)
    fitted = time.perf_counter()
    pred = model.predict(X_pred)
    done = time.perf_counter()
    return model, pred, fitted - start, (done - fitted) * 1000 / len(X_pred) * 1000
