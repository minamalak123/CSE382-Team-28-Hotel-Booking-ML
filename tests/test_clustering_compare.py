import pandas as pd
import pytest

from src.clustering.compare import RANKED_ON, comparison_table, plot_comparison
from src.clustering.tune import CRITERION


def write(dirpath, name, config, **vals):
    row = {"algorithm": name, "config": config, "params": "p", "n_clusters": 4,
           "silhouette": 0.3, "silhouette_x_coverage": 0.3, "davies_bouldin": 1.2,
           "noise_pct": 0.0, "smallest_cluster_pct": 5.0, "largest_cluster_pct": 40.0,
           "stability_ari": 0.9, "fit_seconds": 1.0, **vals}
    pd.DataFrame([row]).to_csv(dirpath / f"{name}_{config}_eval.csv", index=False)


def test_table_collects_baseline_and_tuned_rows(tmp_path):
    write(tmp_path, "kmeans", "baseline", silhouette=0.25)
    write(tmp_path, "kmeans", "tuned")
    write(tmp_path, "hdbscan", "tuned", noise_pct=12.0, silhouette_x_coverage=0.26)
    df = comparison_table(tmp_path)
    assert len(df) == 3
    assert set(zip(df.algorithm, df.config)) == {("kmeans", "baseline"), ("kmeans", "tuned"),
                                                 ("hdbscan", "tuned")}
    assert df.loc[df.algorithm == "hdbscan", "ranked_on"].item() == "silhouette x coverage"


def test_no_files_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        comparison_table(tmp_path)


def test_ranked_on_matches_the_tuning_criterion():
    for name, (metric, _) in CRITERION.items():
        assert RANKED_ON[name] == metric.replace("_x_", " x ")


def test_plot_writes_a_file(tmp_path):
    for a in ("kmeans", "dbscan"):
        write(tmp_path, a, "baseline"); write(tmp_path, a, "tuned")
    path = tmp_path / "cmp.png"
    plot_comparison(comparison_table(tmp_path), path)
    assert path.exists() and path.stat().st_size > 1000
