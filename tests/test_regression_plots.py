import pytest

from src.regression import plots

NAMES = ["1_rmse_default_vs_tuned.png", "2_overfitting_gap.png", "3_year_ablation.png",
         "4_temporal_stress.png", "5_test_results.png"]


@pytest.mark.skipif(not (plots.RESULTS / "test_results_gap_limited.csv").exists(),
                    reason="saved regression results not present")
def test_makes_the_five_pngs_from_saved_results(tmp_path):
    paths = plots.run(out=tmp_path)

    assert [p.name for p in paths] == NAMES
    assert sorted(p.name for p in tmp_path.iterdir()) == NAMES
    assert all(p.stat().st_size > 10_000 for p in paths)
