"""Feature ablation: does IsReturning earn its place in the clustering space?

WHAT AN ABLATION IS
-------------------
An ablation is the simplest experiment in machine learning: take something out,
run everything again, and see what changes. The word is borrowed from surgery -
you remove one part and observe what stops working.

It answers a question that ordinary results cannot. A model that scores 0.31
tells you how good the model is; it does not tell you WHICH of its inputs earned
that 0.31. A feature can sit in the list for months contributing nothing, or
contributing something misleading, and the score alone will never say so. The
only way to find out is to remove it and re-measure.

The rule that makes it valid: change ONE thing. Everything else - the split, the
seed, the tuned parameters, the evaluation rows, the metrics - is held fixed, so
any difference in the results can only have come from the feature you removed.

WHAT THIS PARTICULAR ABLATION FOUND
-----------------------------------
IsReturning is a 0/1 flag marking the ~2.4% of bookings from guests who had
stayed before. It was a clustering feature. Because config.yaml sets
onehot_drop_first = false, a 0/1 flag becomes TWO perfectly redundant one-hot
columns, so it occupied 2 of the 12 categorical dimensions - roughly 8% of the
distance budget for a single flag.

Removing it left every model the same or better (tuned configurations held
fixed, scored on the shared 5,000-row evaluation sample):

    algorithm      silhouette x coverage      other movement
    DBSCAN         0.312 -> 0.324             noise 3.36% -> 2.18%
    K-Means        0.268 -> 0.280             stability 0.964 -> 0.969
    GMM            0.281 -> 0.289             stability 0.982 -> 0.919
    HDBSCAN        0.250 -> 0.249             noise 13.86% -> 9.46%
    Agglomerative  0.276 -> 0.245             stability 0.734 -> 0.867

Both density methods assign MORE bookings once it is gone: the redundant pair
stretched a sparse direction that pushed borderline rows below the density
threshold and into noise. So the flag was not merely useless, it was costing
coverage. It is now profile-only (src/features/feature_lists.py).

THE THIRD NUMBER: flag Jaccard
------------------------------
Beyond the usual metrics this script reports how nearly a single cluster IS the
flag (common.flag_overlap). A score near 1.0 means the algorithm has rediscovered
a column you already had - it looks like a great cluster because the flag was
trivially easy to separate, not because real structure was found.

That is exactly what happened on the Integration branch, where IsReturning was a
standardised NUMERIC column with a full private dimension: K-Means and
Agglomerative both hit Jaccard 1.00, precision and recall both 1.0, and the flag
supplied about a quarter of the headline silhouette. On this branch the same flag
is one-hot encoded inside a weighted block, which dilutes it, and no model went
above 0.44. Same column, same data, opposite conclusion - because of encoding.
That contrast is the reason this script reports Jaccard at all.

HOW TO READ THE OUTPUT
----------------------
Two rows per algorithm, `current` and `with_IsReturning`, differing only in that
one feature. Compare them down each column:

    silhouette_x_coverage   the score models are ranked on; higher is better.
                            Plain silhouette times the share of rows actually
                            clustered, so a model cannot win by dumping hard
                            rows into noise.
    stability_ari           refit on 5 random 80% subsets; 1.0 means the same
                            groups came back every time, ~0.0 means they did not.
                            An unstable partition is not reportable.
    flag_best_jaccard       see above. Near 1.0 is bad news.
    noise_pct               share of bookings assigned to no cluster at all.
    smallest/largest        a "segment" under ~2% is a sliver, not a customer
      _cluster_pct          group; one over ~50% is an undifferentiated blob.

CAVEAT, AND IT MATTERS
----------------------
The tuned parameters are NOT re-tuned here. They are re-read from the saved
tuning_<algorithm>.csv by the same rule that chose them, which has two
consequences. Good: the `current` rows reproduce the published eval CSVs exactly,
so the script is self-checking - if they ever stop matching, something upstream
changed. Limiting: those parameters were chosen by a search that could see the
flag, so this measures what the flag does to a FIXED configuration, not what a
fresh search would have chosen without it. DBSCAN already shifts 12 -> 11
clusters at fixed eps, so a re-tune would move things further.

    python -m src.clustering.ablation
    python -m src.clustering.ablation --algorithms kmeans dbscan

Writes outputs/clustering/ablation_isreturning.csv
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from src.clustering.algorithms import ALGORITHMS, SUPPORTS_N_INIT, describe, make_model
from src.clustering.common import (OUT_DIR, eval_sample, fit_preprocessor, flag_overlap,
                                   load_cluster_data, score_eval, settings)
from src.clustering.tune import TUNING_N_INIT, choose, params_of, stability

FLAG = "IsReturning"
CURRENT, WITH_FLAG = "current", f"with_{FLAG}"
SPACES = (CURRENT, WITH_FLAG)

# tune.py fits Agglomerative on the evaluation sample (it needs O(n^2) memory);
# every other algorithm is fitted on the full training set. Mirrored here so the
# `current` rows reproduce the published numbers.
SAMPLE_FIT = ("agglomerative",)

REPORT = ["space", "algorithm", "n_clusters", "silhouette", "silhouette_x_coverage",
          "noise_pct", "smallest_cluster_pct", "stability_ari", "flag_best_jaccard"]


def categorical_for(space: str, categorical: list[str]) -> list[str]:
    """The current space is the feature list as it stands; the comparison space adds
    the flag back. Adding rather than removing is what keeps this runnable now that
    IsReturning is profile-only."""
    if FLAG in categorical:
        raise SystemExit(
            f"{FLAG} is a clustering feature again, so both spaces would be identical "
            f"and the table would read 'the flag changes nothing' - the opposite of "
            f"what it measured. If that decision is being revisited, swap the two "
            f"spaces deliberately rather than running this as-is.")
    if space == CURRENT:
        return list(categorical)
    if space == WITH_FLAG:
        return [*categorical, FLAG]
    raise ValueError(f"unknown space {space!r}, expected one of {SPACES}")


def whole_to_int(params: dict) -> dict:
    """A CSV round-trip turns every number into a float, and sklearn rejects
    min_samples=272.0 where an int is required. Put whole numbers back as ints."""
    return {k: int(v) if isinstance(v, float) and float(v).is_integer() else v
            for k, v in params.items()}


def tuned_params(name: str) -> dict:
    """The winning configuration of the saved search.

    Read from selection_<name>.csv, which is tune.py's shortlist WITH the stability
    score of each candidate, and re-chosen with tune.choose - the same final rule
    tune.py applied. (tuning_<name>.csv holds the full search but no stability column,
    so the choice cannot be reproduced from it.) Re-deriving the pick rather than
    hard-coding it is what keeps the `current` rows reproducing the published eval
    CSVs: if they ever stop matching, something upstream has changed."""
    path = OUT_DIR / f"selection_{name}.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found - run `python -m src.clustering.tune {name}` first")
    cands = pd.read_csv(path)
    if cands.empty:
        raise SystemExit(f"{path} is empty; re-run `python -m src.clustering.tune {name}`")
    return whole_to_int(params_of(choose(cands, name), cands, name))


def run_one(name: str, space: str, params: dict, Z_tr, Z_ev, ev, seed: int,
            eval_pos) -> dict:
    """Fit once the way tune.py fits, score on the evaluation sample, then measure
    stability on whatever data the model was actually fitted on - refitting DBSCAN on
    a 5,000-row sample with min_samples tuned for 46,867 rows would collapse it to
    noise and read as instability that is not there."""
    extra = ({"n_init": TUNING_N_INIT}
             if name in SUPPORTS_N_INIT and "n_init" not in params else {})
    Z_fit = Z_ev if name in SAMPLE_FIT else Z_tr
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        model = make_model(name, seed, **params, **extra).fit(Z_fit)
    ref = model.predict(Z_fit) if hasattr(model, "predict") else np.asarray(model.labels_)
    if Z_fit is Z_ev:
        labels = ref
    elif hasattr(model, "predict"):
        labels = model.predict(Z_ev)
    else:
        labels = np.asarray(model.labels_)[eval_pos]
    labels = np.asarray(labels)
    return {"space": space, "algorithm": name,
            "params": describe(name, **params, **extra),
            **score_eval(Z_ev, labels),
            "stability_ari": stability(name, params, Z_fit, ref, seed),
            **flag_overlap(labels, ev[FLAG].to_numpy())}


def main() -> None:
    ap = argparse.ArgumentParser(description="Feature ablation for " + FLAG)
    ap.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("1) load -> clean -> engineer -> team split")
    cfg, train, val, numeric, categorical = load_cluster_data()
    st = settings(cfg)
    seed = st["seed"]

    print("2) re-read the tuned configuration of each algorithm")
    params = {name: tuned_params(name) for name in args.algorithms}
    for name, p in params.items():
        extra = {"n_init": TUNING_N_INIT} if name in SUPPORTS_N_INIT and "n_init" not in p else {}
        print(f"   {name:14s} {describe(name, **p, **extra)}")

    rows = []
    for space in SPACES:
        cats = categorical_for(space, categorical)
        print(f"\n3) space '{space}'")
        pre, Z_tr, _ = fit_preprocessor(train, val, numeric, cats, st)
        ev = eval_sample(train, seed, st["eval_sample_size"])
        Z_ev = pre.transform(ev[numeric + cats])
        eval_pos = train.index.get_indexer(ev.index)
        for name in args.algorithms:
            row = run_one(name, space, params[name], Z_tr, Z_ev, ev, seed, eval_pos)
            rows.append(row)
            print(f"   {name:14s} k={row['n_clusters']:<3d} "
                  f"sil_x_cov={row['silhouette_x_coverage']:.3f} "
                  f"stability={row['stability_ari']:.2f} "
                  f"noise={row['noise_pct']:5.2f}% "
                  f"flag_jaccard={row['flag_best_jaccard']:.2f}", flush=True)

    out = pd.DataFrame(rows).round(4)
    path = OUT_DIR / "ablation_isreturning.csv"
    out.to_csv(path, index=False)

    print("\n4) the two spaces side by side "
          "(flag_best_jaccard near 1.0 would mean a cluster IS the flag)\n")
    print(out[REPORT].set_index(["algorithm", "space"]).sort_index().to_string())
    print(f"\nDone -> {path}")


if __name__ == "__main__":
    main()
