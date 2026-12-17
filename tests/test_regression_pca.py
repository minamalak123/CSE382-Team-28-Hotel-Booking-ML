from src.regression import pca
from tests.test_preprocess import fake_bookings

TUNING = {"ridge": {"best_params": {"model__alpha": 3.3}},
          "xgboost": {"best_params": {"model__n_estimators": 20, "model__max_depth": 2}}}


def test_six_rows_and_only_its_own_files(tmp_path):
    df = fake_bookings(300)
    res = pca.run(df.iloc[:220], df.iloc[220:], TUNING, 42, tmp_path)

    names = ["linear_regression", "ridge_tuned", "xgboost_tuned"]
    assert list(zip(res["model"], res["features"])) == [(n, k) for n in names for k in ("none", "pca")]
    none, reduced = res[res["features"] == "none"], res[res["features"] == "pca"]
    assert (reduced["n_model_inputs"].to_numpy() < none["n_model_inputs"].to_numpy()).all()
    assert not [c for c in res.columns if c.startswith("test")]
    assert {p.name for p in tmp_path.iterdir()} == {
        "pca_comparison.csv", "pca_variance.csv", "pca_variance.png"}


def test_tuned_settings_come_from_the_tuning_results():
    m = pca.models(TUNING, 42)
    assert m["ridge_tuned"][1] == {"model__alpha": 3.3}
    assert m["xgboost_tuned"][1] == TUNING["xgboost"]["best_params"]
