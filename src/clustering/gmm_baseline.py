import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.clustering.algorithms import BASELINE, describe, make_model
from src.clustering.tune import stability
from src.clustering.common import (ART_DIR, OUT_DIR, eval_sample, fit_preprocessor,
                                   load_cluster_data, plot_pca, profile, score_eval, settings,
                                   space_record)

NAME = "gmm"


def gmm_extras(model, Z) -> dict:
    proba = model.predict_proba(Z)
    top = proba.max(axis=1)
    return {
        "bic": model.bic(Z),
        "aic": model.aic(Z),
        "mean_max_proba": float(top.mean()),
        "ambiguous_pct": float((top < 0.60).mean() * 100),
        "converged": bool(model.converged_),
        "n_iter": int(model.n_iter_),
    }


def plot_confidence(top_proba, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(top_proba, bins=50, color="tab:purple")
    ax.axvline(0.60, ls="--", c="grey", label="ambiguous below 0.60")
    ax.set_xlabel("probability of the most likely cluster")
    ax.set_ylabel("bookings")
    ax.set_title("GMM assignment confidence (train)")
    ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(exist_ok=True)

    print("1) load -> clean -> engineer -> team split")
    cfg, train, val, numeric, categorical = load_cluster_data()
    st = settings(cfg)
    seed = st["seed"]

    pre, Z_tr, Z_va = fit_preprocessor(train, val, numeric, categorical, st)
    print(f"2) {Z_tr.shape[0]:,} train rows x {Z_tr.shape[1]} dimensions")

    print(f"3) fit baseline GMM ({describe(NAME)})")
    t0 = time.time()
    model = make_model(NAME, seed).fit(Z_tr)
    fit_seconds = time.time() - t0
    labels = model.predict(Z_tr)
    stab = stability(NAME, {"n_init": 1}, Z_tr, labels, seed)
    extras = gmm_extras(model, Z_tr)
    if not extras["converged"]:
        print("   WARNING: EM did not converge; treat this baseline with care")
    print(f"   converged in {extras['n_iter']} iterations, BIC={extras['bic']:,.0f}, "
          f"mean confidence={extras['mean_max_proba']:.3f}")

    joblib.dump(Pipeline([("pre", pre), ("gmm", model)]), ART_DIR / "gmm_baseline.joblib")

    print("4) figures and cluster profiles")
    plot_pca(Z_tr, labels, seed, OUT_DIR / "03_gmm_pca_clusters.png",
             title=f"GMM clusters (train, k={BASELINE[NAME]['n_components']}) in PCA 2-D space")
    plot_confidence(model.predict_proba(Z_tr).max(axis=1), OUT_DIR / "04_gmm_confidence.png")
    prof = profile(train, labels, numeric, categorical)
    prof.to_csv(OUT_DIR / "cluster_profiles_gmm.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(prof)

    print(f"5) score on the shared evaluation sample ({st['eval_sample_size']:,} train rows)")
    ev = eval_sample(train, seed, st["eval_sample_size"])
    Z_ev = pre.transform(ev[numeric + categorical])
    row = {"algorithm": NAME, "config": "baseline", "params": describe(NAME),
           **score_eval(Z_ev, model.predict(Z_ev)),
           "bic_train": extras["bic"], "mean_max_proba_train": extras["mean_max_proba"],
           "stability_ari": stab, "fit_seconds": fit_seconds, **space_record(pre, st)}
    pd.DataFrame([row]).round(4).to_csv(OUT_DIR / "gmm_baseline_eval.csv", index=False)
    print("   " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                            for k, v in row.items() if k not in ("algorithm", "config", "params")))

    print(f"Done -> {OUT_DIR}/ and {ART_DIR}/gmm_baseline.joblib")


if __name__ == "__main__":
    main()
