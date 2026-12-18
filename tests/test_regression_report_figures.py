from src.regression import report_figures


def test_draws_the_three_diagrams(tmp_path):
    paths = report_figures.run(out=tmp_path)

    assert [p.name for p in paths] == ["diagram_1_pipeline.png", "diagram_2_data_use.png",
                                       "diagram_3_boosting.png"]
    assert all(p.stat().st_size > 10_000 for p in paths)
