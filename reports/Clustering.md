# Task C — Clustering

Five algorithms are compared on the same features, the same preprocessing, the same train rows
and the same 5,000-row evaluation sample:

- K-Means
- Gaussian Mixture (GMM)
- Agglomerative (hierarchical)
- DBSCAN
- HDBSCAN

Each one is run in an untuned baseline configuration and then tuned. The test split is never
loaded by clustering, and `IsCanceled` is never an input or a selection criterion. It is
attached to the cluster profiles afterwards, only to describe the groups.

Every number below is read from the CSV files in `outputs/clustering/` and
`outputs/dimred/`. The commands to regenerate them are in the README.

---

## 1. Feature space

### Features

| Block | Columns | Treatment (fitted on train only) |
|---|---|---|
| Numeric (5) | `LeadTime`, `TotalNights`, `TotalGuests`, `ADR`, `TotalOfSpecialRequests` | median impute → Yeo-Johnson power transform, standardised |
| Categorical (3) | `MarketSegment`, `CustomerType`, `IsReturning` | one-hot; levels under 1 % of train pooled into "infrequent"; every level kept |
| Weight | — | the one-hot block is scaled (×2.13) so numbers and categories each hold 50 % of the total variance |

This gives 17 dimensions.

**Why these columns.** They describe the booking as it is made: how far ahead, how long,
for how many people, at what price, with what requests, through which channel, by which
customer type, and whether the guest has been here before. `Country`, `Agent` and `Company`
are left out: their hundreds of one-hot columns would dominate the distances.

**`IsReturning`.** It equals 1 if `IsRepeatedGuest` = 1 or `PreviousBookingsNotCanceled` > 0,
merging two near-constant columns that mark almost the same 2.4 % of bookings. It sits in the
**categorical** block:

- **As a numeric column**, the power transform throws the 2.4 % to about +6.4 standard
  deviations. The distance-based algorithms then build a cluster that is 100 % returning guests
  and nothing else. That is one column, not a booking pattern, and it inflates silhouette.
- **As a category**, it is one weighted 0/1 column like the others.

See the "previous: IsReturning numeric" row in the experiment table below: that version has
the flag cluster, the final one does not.

**Every one-hot level is kept (`drop_first = False`).** With `drop_first`, the dropped level
sits at the origin: it is w from every other level, while two kept levels are w√2 apart. One
category per variable would then look artificially "closer" to all the others. Keeping every
level makes any two different categories exactly w√2 apart.

The cost is a rank-deficient one-hot block. That only matters for GMM with full covariance,
which `reg_covar` handles, and the tuned GMM uses diagonal covariance anyway. On stability the
two options are a split decision (table below), so the equal-distance argument decides.

**The 50/50 weight.** A standardised numeric column has variance 1; a one-hot column has
variance at most 0.25. Unweighted, the number of columns of each type would decide importance.

This is also why a separate k-prototypes model (the textbook algorithm for mixed data) would
add nothing. Two different categories here add 2w² to the squared distance, which is exactly
k-prototypes' γ per categorical mismatch. K-Means in this space already is k-prototypes, with
mean rather than mode centres.

**`DepositType` is excluded.** `Non Refund` bookings cancel 99.8 % of the time, so a cluster
built on it would effectively be a cancellation group. The specification warns against exactly
this kind of answer-dependent grouping. In the experiment it gives the most stable clusters of
all, which is the problem: they lock onto the deposit ≈ cancellation split.

### Feature-space experiment

The experiment is `src/clustering/space_experiment.py`. Silhouette cannot compare different
spaces, so every variant is also judged on measures that do not depend on the space:

- **Stability:** refit K-Means on 5 random 80 % subsets and compare with the full fit using
  the adjusted Rand index (1 = the same clusters every time). It is reported at each variant's
  best k and at a fixed k = 5 for all variants.
- **Flag cluster:** whether one cluster is just the returning guests.

| Variant | Dims | K-Means best k | Flag cluster | Stability at best k | Stability at k = 5 | Smallest cluster % |
|---|---|---|---|---|---|---|
| final: IsReturning categorical | 17 | 11 | no | 0.964 | 0.995 | 4.2 |
| previous: IsReturning numeric | 16 | 7 | **yes** | 0.862 | 0.719 | 2.4 |
| final, drop_first=True (one level per variable dropped) | 14 | 11 | no | 0.984 | 0.956 | 4.3 |
| final + DepositType (rejected, leakage) | 20 | 3 | no | 0.995 | 0.995 | 16.9 |
| final, no one-hot weight (w=1) | 17 | 4 | no | 0.975 | 0.978 | 13.3 |
| final, one-hot weight w=1.5 | 17 | 14 | no | 0.795 | 0.995 | 3.5 |
| final + PCA 90% variance | 8 | 12 | no | 0.972 | 0.992 | 3.6 |
| final + ADR capped at 99.5th pct | 17 | 12 | no | 0.940 | 0.970 | 3.2 |

**Decisions:**

- **`IsReturning` in the categorical block.** It removes the fake cluster and raises stability
  at k = 5 from 0.719 to 0.995.
- **Every level kept, not `drop_first`.** Stability is split: 0.995 vs 0.956 at
  k = 5, and 0.964 vs 0.984 at the best k. The equal-distance argument decides.
- **The 50/50 weight is kept.** Without it the categories barely count; it is a design choice,
  not a measured win.
- **No PCA and no ADR cap.** Neither improves the picture; PCA is compared separately (§5).

---

## 2. Evaluation and selection protocol

| Item | Choice |
|---|---|
| Fit rows | all 46,867 train rows. Agglomerative is the exception: it is O(n²), so it is fitted on the shared 5,000-row evaluation sample (a 46,867-row distance matrix needs ~9 GB) and the other rows get the nearest cluster centre. |
| Scored on | the shared 5,000-row evaluation sample: exact silhouette, Davies–Bouldin, Calinski–Harabasz |
| Score per algorithm | silhouette. For DBSCAN and HDBSCAN: silhouette × share of rows clustered (see below). |
| Usable segmentation | K-Means, GMM, Agglomerative: smallest cluster ≥ 2 %; Agglomerative also largest ≤ 80 %. DBSCAN, HDBSCAN: noise ≤ 30 %, ≤ 20 clusters, largest ≤ 80 %. |
| Restarts | K-Means and GMM: 10 restarts in every search fit and in the final refit |
| Stability | 5 refits on random 80 % subsets, mean adjusted Rand index against the full fit |
| Winner | (1) shortlist the usable configurations within 0.02 of the best score, one per cluster count; (2) take the most stable; (3) stability ties (within 0.01) go to fewer clusters, then the better score |
| Recorded per result | parameters, all metrics, stability, fit time, and the feature-space settings (dimensions, one-hot weight, `drop_first`, pooling) |

Why each rule:

- **Why not just the highest score?** Refitting the same K-Means (k = 5, 10 restarts) with 6
  different seeds moved its silhouette from 0.196 to 0.238. Gaps under about 0.02 are within
  rerun noise, so the score alone cannot rank them. Among configurations the score cannot
  separate, the one that comes out the same when the data changes is the more trustworthy
  segmentation. This is stability-based selection (Ben-Hur et al. 2002; Lange et al. 2004).
- **Why fewer clusters on a tie?** It is the simpler explanation of the same data, and it
  answers the specification's "sensible number of clusters".
- **Why silhouette × coverage for DBSCAN and HDBSCAN?** Their silhouette only counts the rows
  they cluster, so calling hard bookings "noise" raises it. Multiplying by the clustered share
  removes that reward. For algorithms that label every row it equals the silhouette.
- **Why is GMM ranked by silhouette and not BIC?** BIC improves at almost every extra
  component here: the one-hot columns are discrete spikes, and a Gaussian can always fit them
  better with more components. BIC therefore cannot choose the count. It is still logged and
  plotted (`05_gmm_bic.png`).

---

## 3. Results per algorithm

The search spaces are in `config.yaml` (`clustering:`). The full searches are in
`tuning_<algorithm>.csv`, the shortlists with their stability in `selection_<algorithm>.csv`,
and the final rows in `*_baseline_eval.csv` / `*_tuned_eval.csv`.

### 3.1 K-Means

- **Baseline:** k = 5, 10 restarts (the textbook default; the elbow / silhouette / Davies–Bouldin curves in `01_k_search.png` are exploration, not the choice).
- **Search:** n_clusters [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] × init ['k-means++', 'random']. That is 26 configurations, of which 22 are usable.

Shortlist (within 0.02 of the best score) and its stability:

| init | n_clusters | clusters | silhouette | stability |
|---|---|---|---|---|
| k-means++ | 11 | 11 | 0.268 | 0.964 |
| k-means++ | 13 | 13 | 0.265 | 0.878 |
| k-means++ | 10 | 10 | 0.264 | 0.930 |
| k-means++ | 12 | 12 | 0.263 | 0.873 |
| k-means++ | 9 | 9 | 0.262 | 0.679 |
| k-means++ | 15 | 15 | 0.261 | 0.898 |
| random | 6 | 6 | 0.257 | 0.635 |
| k-means++ | 8 | 8 | 0.248 | 0.657 |

Baseline vs tuned:

| | Settings | Clusters | Silhouette | Davies–Bouldin | Smallest % | Largest % | Stability | Fit (s) |
|---|---|---|---|---|---|---|---|---|
| Baseline | n_clusters=5, n_init=10, init=k-means++ | 5 | 0.233 | 1.565 | 9.2 | 39.6 | 0.995 | 0.2 |
| Tuned | init=k-means++, n_clusters=11, n_init=10 | 11 | 0.268 | 1.332 | 4.4 | 16.6 | 0.964 | 0.5 |

Tuning raised silhouette from 0.233 to 0.268 and lowered Davies–Bouldin from 1.565 to 1.332. The baseline's 5 broad clusters are even more stable (0.995 vs 0.964), but they are coarser and less well separated. The 4 rejected settings all made a cluster under 2 % (k = 13–15).

### 3.2 Gaussian Mixture

- **Baseline:** 5 components, full covariance, 1 restart (scikit-learn's defaults).
- **Search:** n_components [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] × covariance_type ['full', 'tied', 'diag', 'spherical'] × init_params ['kmeans', 'random_from_data']. That is 112 configurations, of which 64 are usable.

Shortlist (within 0.02 of the best score) and its stability:

| covariance_type | init_params | n_components | clusters | silhouette | stability |
|---|---|---|---|---|---|
| full | kmeans | 8 | 8 | 0.298 | 0.905 |
| diag | kmeans | 10 | 10 | 0.281 | 0.982 |

Baseline vs tuned:

| | Settings | Clusters | Silhouette | Davies–Bouldin | Smallest % | Largest % | Stability | Fit (s) |
|---|---|---|---|---|---|---|---|---|
| Baseline | covariance_type=full, n_components=5 | 5 | 0.254 | 1.663 | 4.1 | 46.7 | 0.729 | 0.3 |
| Tuned | covariance_type=diag, init_params=kmeans, n_components=10, n_init=10 | 10 | 0.281 | 1.578 | 2.0 | 27.2 | 0.982 | 1.8 |

The highest-scoring usable setting (full covariance, 8 components, silhouette 0.298) was **not** chosen: its stability is 0.905, against 0.982 for the winner. The score gap (0.017) is within rerun noise; the stability gap is not. BIC fell at almost every added component for 7 of the 8 covariance/initialisation combinations, which is why it is logged but not used to choose.

### 3.3 Agglomerative (Ward)

- **Baseline:** Ward linkage, 5 clusters, fitted on the 5,000-row sample (dendrogram: `10_agglomerative_dendrogram.png`).
- **Search:** linkage ['ward', 'complete', 'average'] × n_clusters [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]. That is 42 configurations, of which 14 are usable.

Shortlist (within 0.02 of the best score) and its stability:

| linkage | n_clusters | clusters | silhouette | stability |
|---|---|---|---|---|
| ward | 6 | 6 | 0.279 | 0.725 |
| ward | 4 | 4 | 0.276 | 0.734 |

Baseline vs tuned:

| | Settings | Clusters | Silhouette | Davies–Bouldin | Smallest % | Largest % | Stability | Fit (s) |
|---|---|---|---|---|---|---|---|---|
| Baseline | linkage=ward, n_clusters=5 | 5 | 0.252 | 1.717 | 8.8 | 49.1 | 0.812 | 0.6 |
| Tuned | linkage=ward, n_clusters=4 | 4 | 0.276 | 1.867 | 13.1 | 49.1 | 0.734 | 0.5 |

Only Ward linkage is usable. Average and complete linkage break a size limit at every k: for k ≤ 3 one cluster holds 82–100 % of the bookings, and they keep splitting off tiny clusters (down to 0.02 %). Ward k = 6 and k = 4 tie on stability, so the rule takes the simpler 4. This is the least stable algorithm (0.734, below its baseline's 0.812): it only ever sees a 5,000-row sample, so each refit sees a different 4,000 rows.

### 3.4 DBSCAN

- **Baseline:** min_samples = 2 × 17 dimensions = 34; eps = 1.21 from the knee of the 34-nearest-neighbour distance curve (`07_dbscan_k_distance.png`). Both are derived from the fitted space on every run..
- **Search:** eps [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.25] × min_samples [8, 17, 34, 68, 136, 272]. That is 54 configurations, of which 7 are usable.

Shortlist (within 0.02 of the best score) and its stability:

| eps | min_samples | clusters | silhouette x coverage | stability |
|---|---|---|---|---|
| 2.0 | 68 | 14 | 0.316 | 1.000 |
| 2.0 | 34 | 19 | 0.313 | 1.000 |
| 2.0 | 136 | 13 | 0.313 | 0.999 |
| 2.25 | 272 | 12 | 0.312 | 1.000 |
| 2.25 | 68 | 15 | 0.310 | 1.000 |

Baseline vs tuned:

| | Settings | Clusters | Silhouette | Sil. × coverage | Noise % | Davies–Bouldin | Smallest % | Largest % | Stability | Fit (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | eps=1.21, min_samples=34 | 45 | 0.280 | 0.263 | 6.0 | 1.212 | 0.1 | 19.1 | 0.993 | 3.8 |
| Tuned | eps=2.25, min_samples=272 | 12 | 0.323 | 0.312 | 3.4 | 1.103 | 0.9 | 44.7 | 1.000 | 4.8 |

DBSCAN uses one density threshold for all the data. Below eps = 2.0 nothing is usable (11 to 203 clusters, or too much noise). At eps = 2.0–2.25 the usable settings all reach stability ≈ 1.0, so the tie rule takes the one with the fewest clusters. eps cannot go higher: at 2.5 the neighbour lists no longer fit in memory, and at 2.25 the score is already falling for larger min_samples. The highest score of any algorithm (0.312) comes with a weakness: one cluster holds 44.7 % of bookings and the smallest only 0.9 %.

### 3.5 HDBSCAN

- **Baseline:** min_cluster_size = 1,000 (~2 % of train), min_samples = 34 (2 × dimensions).
- **Search:** min_cluster_size [500, 1000, 1500, 2000, 3000, 4000, 5000, 6000] × min_samples [8, 17, 34, 68, 136, 272, 544] × cluster_selection_method ['eom', 'leaf']. That is 112 configurations, of which 85 are usable.

Shortlist (within 0.02 of the best score) and its stability:

| cluster_selection_method | min_cluster_size | min_samples | clusters | silhouette x coverage | stability |
|---|---|---|---|---|---|
| eom | 3000 | 8 | 7 | 0.265 | 0.911 |
| eom | 2000 | 8 | 8 | 0.250 | 0.935 |
| eom | 1500 | 68 | 9 | 0.249 | 0.835 |
| leaf | 3000 | 272 | 6 | 0.248 | 0.923 |

Baseline vs tuned:

| | Settings | Clusters | Silhouette | Sil. × coverage | Noise % | Davies–Bouldin | Smallest % | Largest % | Stability | Fit (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | min_cluster_size=1000, min_samples=34 | 21 | 0.233 | 0.203 | 12.9 | 1.618 | 2.0 | 8.3 | 0.600 | 22.8 |
| Tuned | cluster_selection_method=eom, min_cluster_size=2000, min_samples=8 | 8 | 0.289 | 0.250 | 13.5 | 1.360 | 5.2 | 19.1 | 0.935 | 16.3 |

Tuning cut 21 small clusters to 8 and raised the coverage-adjusted silhouette from 0.203 to 0.250, and stability from 0.600 to 0.935. The top score (min_cluster_size 3000, 7 clusters, 0.265) lost on stability (0.911). About 13.5 % of bookings stay noise: the mixed groups that form no dense region of their own.

---

## 4. Comparison of all algorithms

Tuned models:

| Algorithm | Clusters | Silhouette | Sil. × coverage | Davies–Bouldin ↓ | Noise % | Smallest % | Largest % | Stability | Labels new bookings |
|---|---|---|---|---|---|---|---|---|---|
| K-Means | 11 | 0.268 | 0.268 | 1.332 | 0.0 | 4.4 | 16.6 | 0.964 | yes |
| Gaussian Mixture | 10 | 0.281 | 0.281 | 1.578 | 0.0 | 2.0 | 27.2 | 0.982 | yes |
| Agglomerative (Ward) | 4 | 0.276 | 0.276 | 1.867 | 0.0 | 13.1 | 49.1 | 0.734 | via nearest centre |
| DBSCAN | 12 | 0.323 | 0.312 | 1.103 | 3.4 | 0.9 | 44.7 | 1.000 | no |
| HDBSCAN | 8 | 0.289 | 0.250 | 1.360 | 13.5 | 5.2 | 19.1 | 0.935 | no |

Figure: `15_comparison.png`. Table: `comparison.csv` (`python -m src.clustering.compare`).

Every algorithm improved its main score with tuning. All of them land in a
narrow band (silhouette 0.268–0.323): the booking
types overlap rather than forming separate islands, which is normal for real booking data.

How to choose between them:

- **Main segmentation and the model to deploy: GMM.** Among the algorithms that label every
  booking it has the best silhouette (0.281) and the best stability
  (0.982). It can also label a new booking (`predict`), which the application
  needs; DBSCAN, HDBSCAN and Ward cannot do that directly.
- **Density cross-check: HDBSCAN.** 8 clusters (none under
  5.2 %) and stability 0.935. It finds the same
  segments as GMM (§6) while choosing the cluster count by itself, which is strong evidence
  that the segments are real. Its 13.5 % noise is the mixed bookings every other
  method has to force into some cluster.
- **DBSCAN has the highest score (0.312) and stability
  (1.000), but a lopsided result**: one cluster of 44.7 %
  plus small pockets (the smallest 0.9 %). It is the best-separated
  description but the least useful segmentation.
- **K-Means** (11 clusters, 0.268, stability
  0.964) gives a finer split of the same segments, including a premium
  high-price online group.
- **Agglomerative** (4 clusters) is the coarsest and the least stable
  (0.734), because it only sees a 5,000-row sample.

---

## 5. Clustering with and without PCA

The experiment is `src/evaluation/dimred_clustering.py`, with results in
`outputs/dimred/dimred_comparison_clustering.csv`.

Each algorithm's baseline is refitted on PCA spaces keeping 90 % and 95 % of the train
variance. It is scored twice:

- **`silhouette_own`:** in its own (PCA) space.
- **`silhouette_full`:** back in the full space, which is the fair comparison.

DBSCAN and HDBSCAN derive `min_samples` (2 × dimensions) and DBSCAN's `eps` (k-distance knee)
anew for every space, because PCA changes both the number of dimensions and the distances.

| Algorithm | Space | Inputs | Variance kept % | Clusters | Silhouette (own space) | Silhouette (full space) | Labels agree with full space (ARI) |
|---|---|---|---|---|---|---|---|
| K-Means | none | 17 | 100.0 | 5 | 0.233 | 0.233 | 1.000 |
| K-Means | pca90 | 8 | 91.0 | 5 | 0.242 | 0.231 | 0.968 |
| K-Means | pca95 | 10 | 96.5 | 5 | 0.237 | 0.233 | 0.996 |
| Gaussian Mixture | none | 17 | 100.0 | 5 | 0.254 | 0.254 | 1.000 |
| Gaussian Mixture | pca90 | 8 | 91.0 | 5 | 0.188 | 0.186 | 0.645 |
| Gaussian Mixture | pca95 | 10 | 96.5 | 5 | 0.264 | 0.259 | 0.889 |
| Agglomerative (Ward) | none | 17 | 100.0 | 5 | 0.252 | 0.252 | 1.000 |
| Agglomerative (Ward) | pca90 | 8 | 91.0 | 5 | 0.252 | 0.249 | 0.867 |
| Agglomerative (Ward) | pca95 | 10 | 96.5 | 5 | 0.266 | 0.255 | 0.994 |
| DBSCAN | none | 17 | 100.0 | 45 | 0.280 | 0.280 | 1.000 |
| DBSCAN | pca90 | 8 | 91.0 | 83 | 0.238 | 0.230 | 0.825 |
| DBSCAN | pca95 | 10 | 96.5 | 91 | 0.247 | 0.263 | 0.838 |
| HDBSCAN | none | 17 | 100.0 | 21 | 0.233 | 0.233 | 1.000 |
| HDBSCAN | pca90 | 8 | 91.0 | 24 | 0.183 | 0.166 | 0.651 |
| HDBSCAN | pca95 | 10 | 96.5 | 23 | 0.204 | 0.201 | 0.658 |

Scored fairly (in the full space), PCA does not improve any algorithm enough to keep
it:

- **K-Means and Agglomerative** barely change: K-Means stays at 0.231–0.233
  against 0.233 without PCA.
- **GMM** gets worse at 90 % (0.186) and only marginally better at 95 %
  (0.259 vs 0.254).
- **DBSCAN and HDBSCAN** get clearly worse. DBSCAN's cluster count also explodes, from
  45 to
  83–91.

The own-space silhouettes are sometimes higher, which shows why they cannot be compared across
spaces. Clustering therefore uses the full 17-dimension space; the 2-D PCA is
used only to draw the cluster plots.

---

## 6. Interpretation

The main segmentation is the tuned GMM (10 clusters; figure `gmm_tuned_pca.png`; table `cluster_profiles_gmm_tuned.csv`). Medians per cluster, on all 46,867 train rows:

| Segment | Size % | What defines it | Lead (days) | Nights | Guests | ADR | Special req. | Non-refundable* | Cancel rate* |
|---|---|---|---|---|---|---|---|---|---|
| Committed online guests | 27.1 | Online TA, transient, about 2 months ahead, higher price, asks for extras | 59 | 3 | 2 | 117 | 1 | 0 % | 27 % |
| Uncommitted online guests | 17.6 | Online TA, transient, same price and lead time, no special requests | 64 | 3 | 2 | 114 | 0 | 0 % | 59 % |
| Agency bookings with deposits | 12.6 | Offline TA/TO, transient, ~3.5 months ahead, half non-refundable | 105 | 3 | 2 | 90 | 0 | 51 % | 59 % |
| Block group bookings | 9.1 | Groups, transient, ~7 months ahead, almost all non-refundable | 215 | 2 | 2 | 80 | 0 | 95 % | 98 % |
| Agency party bookings | 8.7 | Offline TA/TO, transient-party, books far ahead | 135 | 2 | 2 | 96 | 0 | 5 % | 26 % |
| Low-price group parties | 7.9 | Groups, transient-party, cheapest rooms | 98 | 2 | 2 | 74 | 0 | 10 % | 34 % |
| Direct last-minute guests | 6.8 | Direct bookings, short lead time | 18 | 2 | 2 | 114 | 0 | 0 % | 18 % |
| Online party bookings | 4.5 | Online TA, transient-party | 80 | 3 | 2 | 99 | 0 | 1 % | 19 % |
| Corporate short stays | 3.9 | Corporate, solo guests, booked a week ahead | 7 | 2 | 1 | 79 | 0 | 14 % | 24 % |
| Online contract guests | 1.9 | Online TA, contract customers | 21 | 3 | 2 | 105 | 1 | 0 % | 26 % |

\*Non-refundable share and cancel rate are attached **after** clustering, to describe the
groups. Neither is an input, and neither is used for any choice.

**What the segments show:**

- **The booking channel and customer type are the main split.** Lead time, price and special
  requests then separate groups inside a channel. This partly follows from giving the
  categories half of the distance (§1), and it is also how the hotel's business is organised.
- **Online bookings split in two on special requests alone.** The committed and uncommitted
  online groups have about the same price and lead time, but cancel at 27 %
  vs 59 %. The model never saw a cancellation, which suggests
  that asking for extras is a real sign of commitment.
- **Block group bookings** are made about 215 days ahead and
  95 % are non-refundable, yet
  98 % cancel. This group comes out of the market segment and
  lead time alone, without `DepositType`, and matches the dataset's known Non Refund anomaly.
  It is the group a hotel would watch for overbooking.
- **Direct last-minute guests are the most reliable** (18 % cancel).

**The same segments appear across algorithms,** which is good evidence that they are real
structure and not one algorithm's artefact:

- **Block group bookings (95–97 % non-refundable, 98 % cancel):** isolated by GMM, K-Means,
  DBSCAN and HDBSCAN. Agglomerative's coarser 4 clusters merge them with the group parties.
- **Committed vs uncommitted online split:** found by GMM, K-Means and HDBSCAN. DBSCAN and
  Agglomerative keep one large online group.
- **HDBSCAN adds a premium group:** online families (3 guests) paying a median ADR of
  152 with 2 special requests. K-Means finds a similar one.

**How a hotel could use this:**

- watch the block-group and deposit-agency segments for overbooking and deposit policy;
- target committed online guests and direct guests with loyalty offers and upsells;
- treat agency parties and group parties as contract channels, not website traffic.

**Environment note:** results were produced with scikit-learn 1.9.1, NumPy
2.5.3 and SciPy 1.18.1. Other versions can shift the numbers slightly
(HDBSCAN especially). Rerun the commands on the demo machine so the files match what is shown.

---

## 7. Leakage audit (clustering)

- **Features.** Every input is known when the booking is made. Excluded columns:
  - `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges` and
    `RequiredCarParkingSpaces` change or are only known after booking (`PredictionPoint.md`).
  - `DepositType` is excluded because its Non Refund level is a near-copy of the cancellation
    outcome (§1).
- **Target.** `IsCanceled` is never an input (`load_cluster_data` asserts this) and never a
  selection criterion. Every criterion (silhouette, coverage, stability, the size limits) is
  unsupervised. The cancel rates in the profiles, and the "cancel spread" column of the PCA
  experiment, are computed after the fact and never read by any selection code.
- **Data separation.**
  - The preprocessor (power transform, one-hot pooling, block weight) and every PCA are fitted
    on train rows only.
  - Tuning, stability and the evaluation sample use train rows only.
  - The test split is never loaded by clustering.
