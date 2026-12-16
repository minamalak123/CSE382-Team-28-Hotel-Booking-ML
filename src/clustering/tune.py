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
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import Pipeline

from sklearn.neighbors import NearestCentroid


def extender(Z_fit, labels):
    """Nearest-centre classifier that extends the sample's clusters to new rows."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return NearestCentroid().fit(Z_fit, labels)
from src.clustering.algorithms import (ALGORITHMS, DENSITY_BASED, SUPPORTS_N_INIT,
                                       describe, make_model)
from src.clustering.common import (ART_DIR, OUT_DIR, eval_sample, fit_preprocessor,
                                   load_cluster_data, plot_pca, profile, score_eval, settings,
                                   space_record)

# Which number each algorithm is tuned on, and whether lower or higher wins.
CRITERION = {"kmeans": ("silhouette", "max"),
             # BIC falls at almost every extra component on this data (the one-hot columns
             # are discrete spikes a Gaussian can always fit better), so it cannot choose the
             # count. GMM is ranked like the other algorithms; BIC is still logged and plotted.
             "gmm": ("silhouette", "max"),
             "agglomerative": ("silhouette", "max"),
             # density methods: silhouette x share clustered, so dropping rows as noise
             # cannot buy a better score (see common.score)
             "dbscan": ("silhouette_x_coverage", "max"),
             "hdbscan": ("silhouette_x_coverage", "max")}

# Restarts used for every tuned configuration. This is a robustness setting, not a tuned
# parameter: more restarts can only help, so searching over it would be meaningless.
# Measured: with 3 restarts K-Means' silhouette jumped by +-0.02 between neighbouring k
# (noise larger than the real differences), so the search picked the luckiest run.
# 10 restarts make each score reliable.
TUNING_N_INIT = 10
# The winner is refitted with exactly the search setting, so the saved model IS the
# configuration that won (a different n_init can land in a different optimum).
FINAL_N_INIT = TUNING_N_INIT

# Stability check of the winner: refit on STABILITY_REPS random STABILITY_FRAC subsets
# of the fitting rows and compare with the full fit (adjusted Rand index, 1 = identical
# clusters). Purely unsupervised, and unlike silhouette it does not depend on how the
# feature space is scaled, so it is a fair way to compare preprocessing choices too.
STABILITY_REPS = 5
STABILITY_FRAC = 0.8

# Final selection, the same two steps for every algorithm:
#   1. shortlist: every usable configuration within SELECTION_TOL of the best score.
#      Measured: refitting the SAME K-Means (k=5, 10 restarts) with 6 different seeds moves
#      its silhouette by up to 0.04, so gaps under 0.02 are within rerun noise and the
#      metric cannot rank them.
#   2. winner: the most STABLE shortlisted configuration (mean ARI over refits on 80 %
#      subsets). Ties (within STABILITY_TIE) go to the FEWER clusters, then the higher score.
# Stability-based selection of the cluster count: Ben-Hur et al. 2002, Lange et al. 2004.
SELECTION_TOL = 0.02
STABILITY_TIE = 0.01
SHORTLIST_MAX = 8      # distinct cluster counts checked for stability (cost cap)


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
    if name in DENSITY_BASED:
        # HDBSCAN is held to the same three limits as DBSCAN (noise, cluster count,
        # biggest cluster); its min_cluster_size already stops tiny clusters.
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
    params = params_of(best, res, name)
    why = (f"{metric}={best[metric]:,.4g} ({direction}) among {len(ok)} of {len(res)} "
           f"configurations that produced a usable segmentation")
    return params, why


def params_of(best: pd.Series, res: pd.DataFrame, name: str) -> dict:
    """The searched parameters of one results row, as plain Python values."""
    space_cols = [c for c in res.columns if c not in METRIC_COLUMNS
                  and c not in ("n_init", "stability_ari")]
    # "n_clusters" is both a metric column and a real parameter of some algorithms
    # (agglomerative always returns exactly the number asked for), so keep it for those.
    if name in ("kmeans", "agglomerative"):
        space_cols.append("n_clusters")
    plain = lambda v: (int(v) if isinstance(v, np.integer)
                       else float(v) if isinstance(v, np.floating) else v)
    return {c: plain(best[c]) for c in space_cols}


def shortlist(res: pd.DataFrame, name: str, st: dict) -> pd.DataFrame:
    """Usable configurations within SELECTION_TOL of the best score (step 1), the best
    one for each distinct cluster count."""
    metric, direction = CRITERION[name]
    ok = res[eligible(res, name, st)]
    if ok.empty:
        raise RuntimeError(f"No configuration of '{name}' produced a usable segmentation "
                           "under the limits in config.yaml")
    if direction == "max":
        near = ok[ok[metric] >= ok[metric].max() - SELECTION_TOL]
        near = near.sort_values(metric, ascending=False)
    else:
        near = ok[ok[metric] <= ok[metric].min() + SELECTION_TOL]
        near = near.sort_values(metric)
    # one candidate per cluster count (its best-scoring setting), so a smaller count is
    # never pushed out of the stability check just because of score order
    near = near.drop_duplicates("n_clusters")
    return near.head(SHORTLIST_MAX)


def choose(cands: pd.DataFrame, name: str) -> pd.Series:
    """Step 2: most stable; ties within STABILITY_TIE -> fewer clusters -> better score."""
    metric, direction = CRITERION[name]
    top = cands["stability_ari"].max()
    tied = cands[cands["stability_ari"] >= top - STABILITY_TIE]
    sign = -1 if direction == "max" else 1
    order = tied.assign(_m=sign * tied[metric]).sort_values(["n_clusters", "_m"])
    return order.iloc[0].drop("_m")


METRIC_COLUMNS = {"silhouette", "silhouette_x_coverage", "davies_bouldin", "calinski_harabasz", "smallest_cluster_pct",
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
                    mfc="white", mec=line.get_color(), mew=1.5,
                    color=line.get_color())   # explicit colour: does not advance the cycle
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
    panels = [("silhouette_x_coverage", "silhouette x share clustered (higher = better)", False),
              ("n_clusters", "clusters found", True),
              ("noise_pct", "% of bookings left as noise", False)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (col, label, log) in zip(axes, panels):
        for ms, grp in res.groupby("min_samples"):
            grp = grp.sort_values("eps")
            line, = ax.plot(grp["eps"], grp[col], marker="o", ms=5, label=f"min_samples={ms}")
            bad = grp[~ok.loc[grp.index]]
            ax.plot(bad["eps"], bad[col], ls="none", marker="o", ms=5,
                    mfc="white", mec=line.get_color(), mew=1.5,
                    color=line.get_color())   # explicit colour: does not advance the cycle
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


def stability(name: str, params: dict, Z_fit, ref_labels, seed: int,
              reps: int = STABILITY_REPS, frac: float = STABILITY_FRAC) -> float:
    """Mean adjusted Rand index between the full fit's labels and refits on random
    subsets, compared on the rows each subset contains (noise -1 counts as a label).
    Restartable algorithms use TUNING_N_INIT unless `params` sets n_init itself (the
    baselines pass their own, so a baseline is measured exactly as it was fitted)."""
    extra = ({"n_init": TUNING_N_INIT}
             if name in SUPPORTS_N_INIT and "n_init" not in params else {})
    rng = np.random.RandomState(seed)
    scores = []
    for i in range(reps):
        idx = np.sort(rng.choice(len(Z_fit), int(frac * len(Z_fit)), replace=False))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m = make_model(name, seed + i + 1, **params, **extra).fit(Z_fit[idx])
        sub = m.predict(Z_fit[idx]) if hasattr(m, "predict") else m.labels_
        scores.append(adjusted_rand_score(np.asarray(ref_labels)[idx], sub))
    return float(np.mean(scores))


def plot_hdbscan_search(res: pd.DataFrame, best, path: Path, st: dict) -> None:
    """HDBSCAN search against min_cluster_size, one line per min_samples, one row of
    panels per cluster_selection_method: the silhouette it is ranked on, the clusters it
    found and the share left as noise. Hollow = rejected by the limits; star = chosen."""
    ok = eligible(res, "hdbscan", st)
    panels = [("silhouette_x_coverage", "silhouette x share clustered (higher = better)"),
              ("n_clusters", "clusters found"),
              ("noise_pct", "% of bookings left as noise")]
    methods = sorted(res["cluster_selection_method"].unique()) \
        if "cluster_selection_method" in res else [None]
    fig, axes = plt.subplots(len(methods), 3, figsize=(16, 4.2 * len(methods)), squeeze=False)
    for row_axes, method in zip(axes, methods):
        part = res if method is None else res[res["cluster_selection_method"] == method]
        for ax, (col, label) in zip(row_axes, panels):
            for ms, grp in part.groupby("min_samples"):
                grp = grp.sort_values("min_cluster_size")
                line, = ax.plot(grp["min_cluster_size"], grp[col], marker="o", ms=5,
                                label=f"min_samples={ms}")
                bad = grp[~ok.loc[grp.index]]
                ax.plot(bad["min_cluster_size"], bad[col], ls="none", marker="o", ms=5,
                        mfc="white", mec=line.get_color(), mew=1.5,
                    color=line.get_color())   # explicit colour: does not advance the cycle
            if best is not None and best.get("cluster_selection_method", method) == method:
                ax.plot(best["min_cluster_size"], best[col], ls="none", marker="*", ms=20,
                        c="black")
            ax.set_xlabel("min_cluster_size"); ax.set_ylabel(label)
            if method is not None:
                ax.set_title(f"cluster_selection_method = {method}")
        row_axes[1].axhline(st["dbscan_max_clusters"], ls="--", c="grey", lw=1)
        row_axes[2].axhline(st["dbscan_max_noise_pct"], ls="--", c="grey", lw=1)
        row_axes[0].legend(fontsize=8)
    fig.suptitle("HDBSCAN search (hollow = rejected by the limits; star = chosen)")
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

    cands = shortlist(res, name, st).copy()
    print(f"3) {len(cands)} configurations within {SELECTION_TOL} of the best {metric}; "
          f"ranking them by stability")
    stabs = []
    for _, c in cands.iterrows():
        p = params_of(c, res, name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m = make_model(name, seed, **p, **tune_extra).fit(Z_fit)
        ref = m.predict(Z_fit) if hasattr(m, "predict") else m.labels_
        stabs.append(stability(name, p, Z_fit, ref, seed))
        print(f"   {describe(name, **p, **tune_extra):60s} {metric}={c[metric]:.4f} "
              f"clusters={int(c['n_clusters'])} stability={stabs[-1]:.3f}", flush=True)
    cands["stability_ari"] = stabs
    cands.to_csv(OUT_DIR / f"selection_{name}.csv", index=False)
    best = choose(cands, name)
    best_params = params_of(best, res, name)
    print(f"   best: {describe(name, **best_params, **tune_extra)} "
          f"(most stable of the shortlist: {best['stability_ari']:.3f})")

    print("4) refit the winner and save it")
    t0 = time.time()
    extra = {"n_init": FINAL_N_INIT} if name in SUPPORTS_N_INIT else {}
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
    # the star marks the configuration actually CHOSEN (the most stable of the
    # shortlist), which need not be the single highest score
    if name == "dbscan":
        plot_dbscan_search(res, best, OUT_DIR / "09_dbscan_search.png", st)
    if name == "hdbscan":
        plot_hdbscan_search(res, best, OUT_DIR / "14_hdbscan_search.png", st)
    plot_pca(Z_tr, labels, seed, OUT_DIR / f"{name}_tuned_pca.png",
             title=f"{name} tuned ({describe(name, **best_params, **extra)}) in PCA 2-D space")
    profile(train, labels, numeric, categorical).to_csv(
        OUT_DIR / f"cluster_profiles_{name}_tuned.csv")

    print("5) score the winner on the shared evaluation sample")
    if sample_fit:
        lab_ev = model.labels_
    else:
        lab_ev = model.predict(Z_ev) if hasattr(model, "predict") else labels[eval_pos]
    # already measured for this exact configuration (same seed, same n_init) in step 3
    stab = float(best["stability_ari"])
    print(f"   stability (mean ARI over {STABILITY_REPS} refits on {STABILITY_FRAC:.0%} "
          f"subsets): {stab:.3f}")
    row = {"algorithm": name, "config": "tuned", "params": describe(name, **best_params, **extra),
           **score_eval(Z_ev, lab_ev), "stability_ari": stab, "fit_seconds": round(fit_seconds, 4),
           **space_record(pre, st)}
    if name == "gmm":
        row["bic_train"] = model.bic(Z_tr)
        row["mean_max_proba_train"] = float(model.predict_proba(Z_tr).max(axis=1).mean())
    pd.DataFrame([row]).round(4).to_csv(OUT_DIR / f"{name}_tuned_eval.csv", index=False)
    print("   " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                            for k, v in row.items() if k not in ("algorithm", "config", "params")))
    print(f"Done -> {OUT_DIR}/tuning_{name}.csv and {ART_DIR}/{name}_tuned.joblib")


if __name__ == "__main__":
    main()
