from src.regression import interpretation
from tests.test_preprocess import fake_bookings

FROZEN = {"selected_model": "xgboost",
          "best_params": {"model__n_estimators": 20, "model__max_depth": 2}}


def test_writes_its_three_files_from_train_and_val_only(tmp_path):
    df = fake_bookings(300)
    table = interpretation.run(df.iloc[:220], df.iloc[220:], FROZEN, 42, tmp_path, n_repeats=2)

    assert list(table.columns) == ["feature", "rmse_rise_mean", "rmse_rise_sd"]
    assert table["rmse_rise_mean"].is_monotonic_decreasing
    assert {p.name for p in tmp_path.iterdir()} == {
        "permutation_importance.csv", "permutation_importance.png", "pred_vs_actual_val.png"}
