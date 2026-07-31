from pathlib import Path

from nba_prediction.pipeline import run_research_pipeline


def test_pipeline_runs_end_to_end_without_persisting_models(tmp_path: Path):
    metrics = run_research_pipeline(
        data_path="data/sample/games.csv",
        output_dir=tmp_path,
        model_dir=tmp_path / "models",
        rolling_window=3,
        test_size=0.3,
        persist_models=False,
    )

    assert {"majority_baseline", "home_team_baseline", "logistic_regression", "xgboost"} <= metrics.keys()
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "predictions.csv").exists()
    assert (tmp_path / "modeling_frame.csv").exists()
    assert (tmp_path / "strategy_comparison.csv").exists()
    assert (tmp_path / "comparison_summary.md").exists()
    assert (tmp_path / "run_metadata.json").exists()
