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

from sklearn.neighbors import NearestCentroid


def extender(Z_fit, labels):
    """Nearest-centre classifier that extends the sample's clusters to new rows."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return NearestCentroid().fit(Z_fit, labels)
from src.clustering.algorithms import (ALGORITHMS, SUPPORTS_N_INIT, describe,
                                       make_model)
from src.clustering.common import (ART_DIR, OUT_DIR, eval_sample, fit_preprocessor,
                                   load_cluster_data, plot_pca, profile, score_eval, settings)

# Which number each algorithm is tuned on, and whether lower or higher wins.
CRITERION = {"kmeans": ("silhouette", "max"),
             "gmm": ("bic_train", "min"),
             "agglomerative": ("silhouette", "max"),
             "dbscan": ("silhouette", "max")}

# Restarts used for every tuned configuration. This is a robustness setting, not a tuned
# parameter: more restarts can only help, so searching over it would be meaningless.
TUNING_N_INIT = 3


def param_grid(space: dict) -> list[dict]:
    """Every combination of the lists in `space`, in a fixed (sorted) order."""
    keys = sorted(space)
    return [dict(zip(keys, values)) for values in itertools.product(*(space[k] for k in keys))]


def evaluate_config(name: str, params: dict, Z_fit, Z_eval, seed: int, eval_pos=None) -> dict:
    extra = {"n_init": TUNING_N_INIT} if name in SUPPORTS_N_INIT else {}
    row = {**params, **extra}
    t0 = time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model = make_model(name, seed, **params, **extra).fit(Z_fit)
        if hasattr(model, "predict"):
            labels = model.predict(Z_eval)
        elif eval_pos is not None:
            labels = model.labels_[eval_pos]
        else:
            labels = model.labels_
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


def eligible(res: pd.DataFrame, name: str, st: dict) -> pd.Series:
    ok = res["failed"].fillna("") == ""
    ok &= res.get("n_clusters", pd.Series(0, index=res.index)).fillna(0) >= 2
    if name == "dbscan":
        ok &= res["noise_pct"].fillna(100.0) <= st["dbscan_max_noise_pct"]
        ok &= res["n_clusters"].fillna(10**6) <= st["dbscan_max_clusters"]
        ok &= res["largest_cluster_pct"].fillna(100.0) <= st["dbscan_max_largest_pct"]
    else:
        ok &= res["smallest_cluster_pct"].fillna(0.0) >= st["min_cluster_pct"]
    if name == "agglomerative":
        # Ward k=2 splits off ~2% repeat corporate guests from one 98% blob: top
        # silhouette, but not a segmentation. Same 'one blob' limit DBSCAN uses.
        ok &= res["largest_cluster_pct"].fillna(100.0) <= st.get("max_largest_pct", 80.0)
    return ok


def pick_best(res: pd.DataFrame, name: str, st: dict) -> tuple[dict, str]:
    """Best eligible configuration by the algorithm's own criterion.
    Returns (parameters, a sentence explaining the choice)."""
    metric, direction = CRITERION[name]
    ok = res[eligible(res, name, st)]
    if ok.empty:
        raise RuntimeError(f"No configuration of '{name}' produced a usable segmentation "
                           "under the limits in config.yaml")
    best = ok.loc[ok[metric].idxmin() if direction == "min" else ok[metric].idxmax()]
    space_cols = [c for c in res.columns if c not in METRIC_COLUMNS and c != "n_init"]
    # "n_clusters" is both a metric column and a real parameter of some algorithms
    # (agglomerative always returns exactly the number asked for), so keep it for those.
    if name in ("kmeans", "agglomerative"):
        space_cols.append("n_clusters")
    plain = lambda v: (int(v) if isinstance(v, np.integer)
                       else float(v) if isinstance(v, np.floating) else v)
    params = {c: plain(best[c]) for c in space_cols}
    why = (f"{metric}={best[metric]:,.4g} ({direction}) among {len(ok)} of {len(res)} "
           f"configurations that produced a usable segmentation")
    return params, why


METRIC_COLUMNS = {"silhouette", "davies_bouldin", "calinski_harabasz", "smallest_cluster_pct",
                  "largest_cluster_pct", "n_clusters", "noise_pct", "bic_train", "aic_train",
                  "mean_max_proba_train", "converged", "failed", "fit_seconds"}


def plot_gmm_search(res: pd.DataFrame, best: dict, path: Path, st: dict) -> None:
    """BIC against the number of components, one line per covariance shape, one panel per
    initialisation. Lower is better. A hollow marker means the configuration was rejected
    because one of its clusters held less than min_cluster_pct of the bookings, which is
    why the chosen point (star) is not always the lowest point on the curve."""
    min_pct = st["min_cluster_pct"]
    inits = sorted(res["init_params"].unique())
    fig, axes = plt.subplots(1, len(inits), figsize=(6.5 * len(inits), 4.5), squeeze=False)
    for ax, init in zip(axes[0], inits):
        part = res[res["init_params"] == init]
        for cov, grp in part.groupby("covariance_type"):
            grp = grp.sort_values("n_components")
            line, = ax.plot(grp["n_components"], grp["bic_train"], marker="o", ms=6, label=cov)
            bad = grp[~eligible(grp, "gmm", st)]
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


def plot_dbscan_search(res: pd.DataFrame, best: dict, path: Path, st: dict) -> None:
    """Three views of the DBSCAN search against eps, one line per min_samples:
    the silhouette it is ranked on, how many clusters it found, and how much data it
    threw away as noise. Hollow markers are configurations the limits rejected, which
    is why the chosen point (star) is far from the highest silhouette."""
    ok = eligible(res, "dbscan", st)
    panels = [("silhouette", "silhouette on clustered rows (higher = better)", False),
              ("n_clusters", "clusters found", True),
              ("noise_pct", "% of bookings left as noise", False)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (col, label, log) in zip(axes, panels):
        for ms, grp in res.groupby("min_samples"):
            grp = grp.sort_values("eps")
            line, = ax.plot(grp["eps"], grp[col], marker="o", ms=5, label=f"min_samples={ms}")
            bad = grp[~ok.loc[grp.index]]
            ax.plot(bad["eps"], bad[col], ls="none", marker="o", ms=5,
                    mfc="white", mec=line.get_color(), mew=1.5)
        if best is not None:
            ax.plot(best["eps"], best[col], ls="none", marker="*", ms=20, c="black")
        if log:
            ax.set_yscale("log")
        ax.set_xlabel("eps (neighbourhood radius)"); ax.set_ylabel(label)
    axes[1].axhline(st["dbscan_max_clusters"], ls="--", c="grey", lw=1)
    axes[2].axhline(st["dbscan_max_noise_pct"], ls="--", c="grey", lw=1)
    axes[0].legend(fontsize=8)
    fig.suptitle("DBSCAN search (hollow = rejected by the limits; star = chosen)")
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
    seed = st["seed"]
    space = (cfg.get("clustering", {}) or {}).get(name)
    if not space:
        raise SystemExit(f"config.yaml has no clustering.{name} search space")

    pre, Z_tr, _ = fit_preprocessor(train, val, numeric, categorical, st)
    ev = eval_sample(train, seed, st["eval_sample_size"])
    Z_ev = pre.transform(ev[numeric + categorical])
    # Algorithms with no predict() are fitted on the whole training set; the evaluation
    # rows are a subset of it, so their labels are read back out by position.
    eval_pos = train.index.get_indexer(ev.index)

    grid = param_grid(space)
    tune_extra = {"n_init": TUNING_N_INIT} if name in SUPPORTS_N_INIT else {}
    metric, direction = CRITERION[name]
    print(f"2) search {len(grid)} configurations of '{name}'; "
          f"ranked by {metric} ({direction})")
    # Agglomerative needs O(n^2) memory, so it is fitted on the shared evaluation sample
    # itself (see agglomerative_baseline.py); its labels_ are then the evaluation labels.
    sample_fit = name == "agglomerative"
    Z_fit, fit_pos = (Z_ev, None) if sample_fit else (Z_tr, eval_pos)
    rows = []
    for i, params in enumerate(grid, 1):
        row = evaluate_config(name, params, Z_fit, Z_ev, seed, fit_pos)
        rows.append(row)
        print(f"   [{i:3d}/{len(grid)}] {describe(name, **params, **tune_extra):52s} "
              f"{metric}={row.get(metric, float('nan')):>12,.4g} "
              f"clusters={row.get('n_clusters', -1):>4} "
              f"noise={row.get('noise_pct', float('nan')):5.1f}% "
              f"largest={row.get('largest_cluster_pct', float('nan')):5.1f}%"
              f"{'  FAILED' if row['failed'] else ''}")
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / f"tuning_{name}.csv", index=False)
    n_ok = int(eligible(res, name, st).sum())
    print(f"   {n_ok} of {len(res)} configurations produced a usable segmentation")

    best_params, why = pick_best(res, name, st)
    print(f"3) best: {describe(name, **best_params, **tune_extra)}\n   chosen by {why}")

    print("4) refit the winner and save it")
    t0 = time.time()
    extra = {"n_init": TUNING_N_INIT} if name in SUPPORTS_N_INIT else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = make_model(name, seed, **best_params, **extra).fit(Z_fit)
    fit_seconds = time.time() - t0
    if sample_fit:
        # extend the sample's clusters to all train rows by nearest cluster centre
        saved = extender(Z_ev, model.labels_)
        labels = saved.predict(Z_tr)
    else:
        saved = model
        labels = model.predict(Z_tr) if hasattr(model, "predict") else model.labels_
    joblib.dump(Pipeline([("pre", pre), (name, saved)]), ART_DIR / f"{name}_tuned.joblib")

    if name == "gmm":
        plot_gmm_search(res, {**best_params, "_bic": model.bic(Z_tr)},
                        OUT_DIR / "05_gmm_bic.png", st)
    if name == "dbscan":
        chosen = res[eligible(res, name, st)]
        chosen = chosen.loc[chosen[metric].idxmax()]
        plot_dbscan_search(res, chosen, OUT_DIR / "09_dbscan_search.png", st)
    plot_pca(Z_tr, labels, seed, OUT_DIR / f"{name}_tuned_pca.png",
             title=f"{name} tuned ({describe(name, **best_params, **tune_extra)}) in PCA 2-D space")
    profile(train, labels, numeric, categorical).to_csv(
        OUT_DIR / f"cluster_profiles_{name}_tuned.csv")

    print("5) score the winner on the shared evaluation sample")
    if sample_fit:
        lab_ev = model.labels_
    else:
        lab_ev = model.predict(Z_ev) if hasattr(model, "predict") else labels[eval_pos]
    row = {"algorithm": name, "config": "tuned", "params": describe(name, **best_params, **tune_extra),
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
