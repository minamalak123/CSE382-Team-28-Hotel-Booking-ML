"""
preprocess.py - Reusable impute/encode/scale pipelines per task.

Run from project root:  python -m src.features.preprocess
Everything is FITTED ON TRAIN ONLY; val/test are only transformed.

Complexity (n rows, p output columns):
  fit/transform Time O(n*p), Space O(n*p)  (~47k x 108 floats ≈ 41 MB)
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, PowerTransformer,
                                   StandardScaler)

from src.data.eda import CONFIG_PATH, load_config, load_h2
from src.data.split import clean_rows, load_split
from src.features.feature_lists import (TASKS, add_engineered_features,
                                        get_feature_lists, select_features)

MIN_FREQ = 0.005          # categories in <0.5% of train rows -> "infrequent"

# ---------------------------------------------------------------- clustering defaults
# Clustering is distance-based, so every choice here changes what "similar" means.
CLUSTER_MIN_FREQ = 0.01    # pool categories under 1% of train rows -> "infrequent"
CLUSTER_DROP_FIRST = False # keep EVERY level. With drop_first the dropped level sits at
                           # the origin: it is w from every other level while two kept
                           # levels are w*sqrt(2) apart, so one category per variable
                           # looks artificially "closer" to all the others. Keeping all
                           # levels makes any two different categories exactly w*sqrt(2)
                           # apart (tests/test_clustering_common.py). The cost - a
                           # rank-deficient one-hot block - only matters for
                           # GMM(covariance_type="full"), which reg_covar handles.
                           # Measured (space_experiment.csv): stability is a split
                           # decision (k=5: 0.995 kept vs 0.956 dropped; best k: 0.964 vs
                           # 0.984), so the equal-distance argument decides.
CLUSTER_CAT_WEIGHT = "auto"  # "auto" = give the one-hot block the same total variance as
                             # the numeric block (Gower's convention for mixed types).
                             # A number applies that factor directly; 1.0 = unweighted.
CLUSTER_PCA_VAR = None     # None = no PCA here. PCA is a COMPARED variant
                           # (src/evaluation/dimred_clustering.py), not a hidden default.
ART_DIR = Path("artifacts")
OUT_DIR = Path("outputs/preprocess")


def as_object_array(X):
    """Categories as an object array: lets integer flags share the string imputer."""
    return np.asarray(X, dtype=object)


class CategoricalBlockWeight(BaseEstimator, TransformerMixin):
    """Multiply the trailing (one-hot) columns so the two blocks carry equal distance.

    WHY. A standardised numeric column has variance exactly 1. A one-hot column has
    variance p(1-p) <= 0.25. So in an unweighted mixed space the NUMBER of columns of
    each type decides importance, not their information.

    WHAT "auto" DOES. weight_ = sqrt(var_numeric_block / var_onehot_block), measured on
    the rows it is FITTED on, so the two blocks end up with the same total variance.
    The weight multiplies VALUES, so variance scales by its SQUARE.

    Link to k-prototypes (Huang 1998), the textbook algorithm for mixed data: two
    different categories are w*sqrt(2) apart here, i.e. they add 2*w^2 to the squared
    distance - exactly k-prototypes' gamma per categorical mismatch. K-Means in this
    space is therefore k-prototypes with gamma = 2*w^2 and mean (not mode) centres.

    Scaling only ever applies to columns n_numeric: onwards.
    Complexity: fit Time O(n*p), Space O(p); transform Time O(n*p), Space O(n*p).
    """

    def __init__(self, n_numeric: int, weight: float | str = CLUSTER_CAT_WEIGHT):
        self.n_numeric = n_numeric
        self.weight = weight

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n, p = self.n_numeric, X.shape[1]
        if not 0 <= n <= p:
            raise ValueError(f"n_numeric={n} outside the {p} columns received")
        self.numeric_variance_ = float(X[:, :n].var(axis=0).sum())
        self.categorical_variance_ = float(X[:, n:].var(axis=0).sum())
        if isinstance(self.weight, str):
            if self.weight != "auto":
                raise ValueError(f"weight must be a number or 'auto', got {self.weight!r}")
            usable = n > 0 and n < p and self.categorical_variance_ > 0
            self.weight_ = (float(np.sqrt(self.numeric_variance_ / self.categorical_variance_))
                            if usable else 1.0)
        else:
            self.weight_ = float(self.weight)
            if self.weight_ < 0:
                raise ValueError("weight must not be negative")
        self.n_features_in_ = p
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"expected {self.n_features_in_} columns, got {X.shape[1]}")
        if self.weight_ != 1.0:
            X[:, self.n_numeric:] *= self.weight_
        return X

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        return np.asarray(input_features, dtype=object)

    def block_shares(self) -> dict:
        """Share of the WEIGHTED total variance held by each block (for the report)."""
        vc = self.categorical_variance_ * self.weight_ ** 2
        total = self.numeric_variance_ + vc
        if total <= 0:
            return {"numeric_pct": 0.0, "categorical_pct": 0.0, "weight": self.weight_}
        return {"numeric_pct": self.numeric_variance_ / total * 100,
                "categorical_pct": vc / total * 100, "weight": self.weight_}


def build_clustering_preprocessor(
    numeric: list[str],
    categorical: list[str],
    pca_var: float | None = CLUSTER_PCA_VAR,
    cat_weight: float | str = CLUSTER_CAT_WEIGHT,
    drop_first: bool = CLUSTER_DROP_FIRST,
    min_frequency: float = CLUSTER_MIN_FREQ,
    random_state: int = 42,
) -> Pipeline:
    """The clustering feature space, fitted on TRAIN rows only.

    1. numeric: median impute -> Yeo-Johnson PowerTransformer(standardize=True).
       Yeo-Johnson straightens the long right tails (LeadTime, TotalNights) without
       needing a separate log step, and standardising puts every column at variance 1.
    2. categorical: constant impute -> one-hot, rare levels pooled into "infrequent";
       every level kept by default (see CLUSTER_DROP_FIRST for why).
    3. CategoricalBlockWeight: give the one-hot block the same say as the numeric block.
    4. optional PCA, for the dimensionality-reduction comparison only.

    Keep every near-constant flag out of step 1: a 98%-zero column put through
    PowerTransformer(standardize=True) collapses to a two-valued step (measured:
    lambda = -39.1, zeros -> -0.13, EVERY non-zero -> +7.60), which encodes its sign and
    destroys its magnitude. The two raw returning-guest columns are merged into one
    engineered flag (IsReturning), and that flag goes in the CATEGORICAL block: there it
    is one 0/1 column weighted like every other category. As a numeric column it reached
    6.4 standard deviations and K-Means spent a whole cluster on it (one cluster held
    100% of the returning guests and nothing else; see reports/Clustering.md).

    Complexity: fit Time O(n*p + n*log n) (the power transform's lambda search),
    Space O(n*p). ~0.9 s for n = 46,867, p = 17.
    """
    numeric, categorical = list(numeric), list(categorical)
    ct = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("power", PowerTransformer(method="yeo-johnson", standardize=True)),
        ]), numeric),
        ("cat", Pipeline([
            # object dtype first, so a 0/1 flag can be imputed with the string "Missing"
            ("as_object", FunctionTransformer(as_object_array, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=min_frequency,
                                     drop="first" if drop_first else None,
                                     sparse_output=False)),
        ]), categorical),
    ])
    steps: list[tuple[str, object]] = [
        ("ct", ct),
        ("weight", CategoricalBlockWeight(len(numeric), cat_weight)),
    ]
    if pca_var is not None:
        steps.append(("pca", PCA(n_components=pca_var, svd_solver="full",
                                 random_state=random_state)))
    return Pipeline(steps)


def build_preprocessor(task: str, strict: bool = False) -> ColumnTransformer | Pipeline:
    fl = get_feature_lists(task, strict)
    if task == "clustering":
        return build_clustering_preprocessor(fl["numeric"], fl["categorical"])
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=MIN_FREQ, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, fl["numeric"]),
        ("cat", categorical, fl["categorical"]),
    ])


def make_model_pipeline(task: str, model, strict: bool = False) -> Pipeline:
    """Preprocessor + model as ONE object: fit(train) learns both, CV stays leak-free."""
    return Pipeline([("prep", build_preprocessor(task, strict)), ("model", model)])


def main() -> None:
    cfg = load_config(CONFIG_PATH)
    df = clean_rows(load_h2(Path(cfg["paths"]["raw_data"])), cfg["data"]["max_valid_adr"])
    train, val, _ = load_split(add_engineered_features(df))   # test stays locked away

    ART_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        X_tr, _ = select_features(train, task)
        X_va, _ = select_features(val, task)
        prep = build_preprocessor(task).fit(X_tr)              # FIT ON TRAIN ONLY
        Z_va = prep.transform(X_va)
        if np.isnan(Z_va).any():
            raise RuntimeError(f"{task}: NaN after preprocessing")
        joblib.dump(prep, ART_DIR / f"preprocessor_{task}.joblib")
        pd.Series(prep.get_feature_names_out(), name="feature").to_csv(
            OUT_DIR / f"feature_names_{task}.csv", index=False)
        print(f"{task:15s} {X_tr.shape[1]:>3} raw cols -> {Z_va.shape[1]:>3} model cols")


if __name__ == "__main__":
    main()