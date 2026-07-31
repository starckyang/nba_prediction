from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from nba_prediction.comparison import build_strategy_comparison, write_comparison_summary
from nba_prediction.data import load_games
from nba_prediction.evaluation import evaluate_predictions
from nba_prediction.features import FeatureConfig, build_modeling_frame, feature_columns
from nba_prediction.models import model_registry
from nba_prediction.split import time_based_train_test_split


def run_research_pipeline(
    data_path: str | Path,
    output_dir: str | Path = "artifacts",
    model_dir: str | Path = "models",
    rolling_window: int = 5,
    test_size: float = 0.25,
    random_state: int = 42,
    persist_models: bool = True,
) -> dict[str, dict[str, float]]:
    output_dir = Path(output_dir)
    model_dir = Path(model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if persist_models:
        model_dir.mkdir(parents=True, exist_ok=True)

    games = load_games(data_path)
    modeling_frame = build_modeling_frame(games, FeatureConfig(rolling_window=rolling_window))
    features = feature_columns(modeling_frame)
    if not features:
        raise ValueError("No numeric model features were generated.")

    train, test = time_based_train_test_split(modeling_frame, test_size=test_size)
    X_train, y_train = train[features], train["home_win"]
    X_test, y_test = test[features], test["home_win"]

    metrics: dict[str, dict[str, float]] = {}
    model_probabilities: dict[str, object] = {}
    predictions = test[["game_id", "game_date", "season", "home_team", "away_team", "home_win"]].copy()

    for name, model in model_registry(random_state=random_state).items():
        model.fit(X_train, y_train)
        y_proba = model.predict_proba(X_test)
        positive = y_proba[:, 1] if y_proba.ndim == 2 and y_proba.shape[1] > 1 else y_proba
        metrics[name] = evaluate_predictions(y_test, y_proba)
        model_probabilities[name] = positive
        predictions[f"{name}_home_win_probability"] = positive
        if persist_models:
            joblib.dump(model, model_dir / f"{name}.joblib")

    comparison = build_strategy_comparison(y_test, model_probabilities)
    run_metadata = {
        "data_path": str(data_path),
        "train_games": int(len(train)),
        "test_games": int(len(test)),
        "test_size": float(test_size),
        "rolling_window": int(rolling_window),
        "random_state": int(random_state),
        "warning": (
            "Sample holdout is small; metrics are suitable for pipeline validation only."
            if len(test) < 200
            else None
        ),
    }

    modeling_frame.to_csv(output_dir / "modeling_frame.csv", index=False)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    comparison.to_csv(output_dir / "strategy_comparison.csv", index=False)
    write_comparison_summary(comparison, str(output_dir / "comparison_summary.md"), holdout_games=len(test))
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, sort_keys=True)
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(run_metadata, file, indent=2, sort_keys=True)

    return metrics
