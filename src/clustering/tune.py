
import argparse
import itertools
import time
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline

from src.clustering.algorithms import ALGORITHMS, describe, make_model
from src.clustering.common import (ART_DIR, OUT_DIR, eval_sample, fit_preprocessor,
                                   load_cluster_data, plot_pca, profile, score_eval, settings)

# Which number each algorithm is tuned on, and whether lower or higher wins.
CRITERION = {"kmeans": ("silhouette", "max"),
             "gmm": ("bic_train", "min"),
             "agglomerative": ("silhouette", "max")}

# Restarts used for every tuned configuration. This is a robustness setting, not a tuned
# parameter: more restarts can only help, so searching over it would be meaningless.
TUNING_N_INIT = 3


def param_grid(space: dict) -> list[dict]:
    """Every combination of the lists in `space`, in a fixed (sorted) order."""
    keys = sorted(space)
    return [dict(zip(keys, values)) for values in itertools.product(*(space[k] for k in keys))]


def evaluate_config(name: str, params: dict, Z_fit, Z_eval, seed: int) -> dict:
    """Fit one configuration and score it. A configuration that cannot be fitted (for
    example a singular covariance) is recorded as invalid instead of stopping the search."""
    row = {**params, "n_init": TUNING_N_INIT if name != "agglomerative" else 1}
    t0 = time.time()
    try:
        extra = {} if name == "agglomerative" else {"n_init": TUNING_N_INIT}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model = make_model(name, seed, **params, **extra).fit(Z_fit)
        labels = model.predict(Z_eval) if hasattr(model, "predict") else model.labels_
        row.update(score_eval(Z_eval, labels))
        if name == "gmm":
            row["bic_train"] = model.bic(Z_fit)
            row["aic_train"] = model.aic(Z_fit)
            row["mean_max_proba_train"] = float(model.predict_proba(Z_fit).max(axis=1).mean())
            row["converged"] = bool(model.converged_)
        row["failed"] = ""
    except Exception as exc:                      # noqa: BLE001 - any fit failure is data
        row["failed"] = f"{type(exc).__name__}: {exc}"[:120]
    row["fit_seconds"] = round(time.time() - t0, 2)
    return row


def eligible(res: pd.DataFrame, min_pct: float) -> pd.Series:
    """A configuration counts only if it fitted and every cluster is big enough."""
    return (res["failed"] == "") & (res["smallest_cluster_pct"] >= min_pct)


def pick_best(res: pd.DataFrame, name: str, min_pct: float) -> tuple[dict, str]:
    """Best eligible configuration by the algorithm's own criterion.
    Returns (parameters, a sentence explaining the choice)."""
    metric, direction = CRITERION[name]
    ok = res[eligible(res, min_pct)]
    if ok.empty:
        raise RuntimeError(f"No configuration left every cluster above {min_pct}% of rows")
    best = ok.loc[ok[metric].idxmin() if direction == "min" else ok[metric].idxmax()]
    space_cols = [c for c in res.columns if c not in METRIC_COLUMNS]
    params = {c: best[c] for c in space_cols if c != "n_init"}
    params = {k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in params.items()}
    why = (f"{metric}={best[metric]:,.4g} ({direction}) among {len(ok)} of {len(res)} "
           f"configurations with every cluster >= {min_pct}% of rows")
    return params, why


METRIC_COLUMNS = {"silhouette", "davies_bouldin", "calinski_harabasz", "smallest_cluster_pct",
                  "n_clusters", "bic_train", "aic_train", "mean_max_proba_train", "converged",
                  "failed", "fit_seconds"}


def plot_gmm_search(res: pd.DataFrame, best: dict, path: Path, min_pct: float) -> None:
    """BIC against the number of components, one line per covariance shape, one panel per
    initialisation. Lower is better. A hollow marker means the configuration was rejected
    because one of its clusters held less than min_pct of the bookings, which is why the
    chosen point (star) is not always the lowest point on the curve."""
    inits = sorted(res["init_params"].unique())
    fig, axes = plt.subplots(1, len(inits), figsize=(6.5 * len(inits), 4.5), squeeze=False)
    for ax, init in zip(axes[0], inits):
        part = res[res["init_params"] == init]
        for cov, grp in part.groupby("covariance_type"):
            grp = grp.sort_values("n_components")
            line, = ax.plot(grp["n_components"], grp["bic_train"], marker="o", ms=6, label=cov)
            bad = grp[~eligible(grp, min_pct)]
            ax.plot(bad["n_components"], bad["bic_train"], ls="none", marker="o", ms=6,
                    mfc="white", mec=line.get_color(), mew=1.5)
        if best.get("init_params") == init:
            ax.plot(best["n_components"], best["_bic"], ls="none", marker="*", ms=20,
                    c="black", label="chosen")
        ax.set_title(f"init_params = {init}")
        ax.set_xlabel("n_components"); ax.set_ylabel("BIC on train (lower = better)")
        ax.legend(title="covariance", loc="upper right", fontsize=8)
    fig.suptitle(f"GMM search: BIC by number of components "
                 f"(hollow = a cluster below {min_pct:g}% of bookings, so not eligible)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Tune one clustering algorithm.")
    ap.add_argument("algorithm", choices=ALGORITHMS)
    args = ap.parse_args()
    name = args.algorithm

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(exist_ok=True)

    print("1) load -> clean -> engineer -> team split")
    cfg, train, val, numeric, categorical = load_cluster_data()
    st = settings(cfg)
    seed, min_pct = st["seed"], st["min_cluster_pct"]
    space = (cfg.get("clustering", {}) or {}).get(name)
    if not space:
        raise SystemExit(f"config.yaml has no clustering.{name} search space")

    pre, Z_tr, _ = fit_preprocessor(train, val, numeric, categorical)
    ev = eval_sample(train, seed, st["eval_sample_size"])
    Z_ev = pre.transform(ev[numeric + categorical])

    grid = param_grid(space)
    print(f"2) search {len(grid)} configurations of '{name}' "
          f"(n_init={TUNING_N_INIT}); ranked by {CRITERION[name][0]} ({CRITERION[name][1]})")
    rows = []
    for i, params in enumerate(grid, 1):
        row = evaluate_config(name, params, Z_tr, Z_ev, seed)
        rows.append(row)
        flag = "FAILED" if row["failed"] else ("ok   " if row["smallest_cluster_pct"] >= min_pct
                                               else "small")
        metric = CRITERION[name][0]
        value = row.get(metric, float("nan"))
        print(f"   [{i:3d}/{len(grid)}] {flag} {describe(name, **params):55s} "
              f"{metric}={value:>12,.4g} smallest={row.get('smallest_cluster_pct', float('nan')):5.2f}%")
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / f"tuning_{name}.csv", index=False)

    best_params, why = pick_best(res, name, min_pct)
    print(f"3) best: {describe(name, **best_params)}\n   chosen by {why}")

    print("4) refit the winner and save it")
    t0 = time.time()
    extra = {} if name == "agglomerative" else {"n_init": TUNING_N_INIT}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = make_model(name, seed, **best_params, **extra).fit(Z_tr)
    fit_seconds = time.time() - t0
    labels = model.predict(Z_tr) if hasattr(model, "predict") else model.labels_
    joblib.dump(Pipeline([("pre", pre), (name, model)]), ART_DIR / f"{name}_tuned.joblib")

    if name == "gmm":
        best_row = {**best_params, "_bic": model.bic(Z_tr)}
        plot_gmm_search(res, best_row, OUT_DIR / "05_gmm_bic.png", min_pct)
    plot_pca(Z_tr, labels, seed, OUT_DIR / f"06_{name}_tuned_pca.png",
             title=f"{name} tuned ({describe(name, **best_params)}) in PCA 2-D space")
    profile(train, labels, numeric, categorical).to_csv(
        OUT_DIR / f"cluster_profiles_{name}_tuned.csv")

    print("5) score the winner on the shared evaluation sample")
    lab_ev = model.predict(Z_ev) if hasattr(model, "predict") else model.labels_
    row = {"algorithm": name, "config": "tuned", "params": describe(name, **best_params),
           **score_eval(Z_ev, lab_ev), "fit_seconds": round(fit_seconds, 4)}
    if name == "gmm":
        row["bic_train"] = model.bic(Z_tr)
        row["mean_max_proba_train"] = float(model.predict_proba(Z_tr).max(axis=1).mean())
    pd.DataFrame([row]).round(4).to_csv(OUT_DIR / f"{name}_tuned_eval.csv", index=False)
    print("   " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                            for k, v in row.items() if k not in ("algorithm", "config", "params")))
    print(f"Done -> {OUT_DIR}/tuning_{name}.csv and {ART_DIR}/{name}_tuned.joblib")


if __name__ == "__main__":
    main()
