from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from nba_prediction.comparison import build_strategy_comparison, write_comparison_summary
from nba_prediction.evaluation import evaluate_predictions
from nba_prediction.models import model_registry
from nba_prediction.reference_data import load_prepared_modeling_data
from nba_prediction.split import time_based_train_test_split


def run_prepared_pipeline(
    data_path: str | Path,
    output_dir: str | Path = "artifacts/reference",
    model_dir: str | Path = "models/reference",
    test_size: float = 0.2,
    random_state: int = 42,
    persist_models: bool = True,
) -> dict[str, dict[str, float]]:
    output_dir = Path(output_dir)
    model_dir = Path(model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if persist_models:
        model_dir.mkdir(parents=True, exist_ok=True)

    frame, feature_cols = load_prepared_modeling_data(data_path)
    train, test = time_based_train_test_split(frame, test_size=test_size)
    X_train, y_train = train[feature_cols], train["home_win"]
    X_test, y_test = test[feature_cols], test["home_win"]

    metrics: dict[str, dict[str, float]] = {}
    model_probabilities: dict[str, object] = {}
    predictions = test[["game_date", "season", "home_team", "away_team", "home_win"]].copy()

    for name, model in model_registry(random_state=random_state).items():
        model.fit(X_train, y_train)
        y_proba = model.predict_proba(X_test)
        positive = y_proba[:, 1] if y_proba.ndim == 2 and y_proba.shape[1] > 1 else y_proba
        metrics[name] = evaluate_predictions(y_test, y_proba)
        model_probabilities[name] = positive
        predictions[f"{name}_home_win_probability"] = positive
        if persist_models:
            joblib.dump(model, model_dir / f"{name}.joblib")

    strategy_probabilities = _prepared_strategy_probabilities(test)
    comparison = build_strategy_comparison(y_test, model_probabilities, strategy_probabilities)
    metadata = {
        "data_path": str(data_path),
        "feature_count": len(feature_cols),
        "train_games": int(len(train)),
        "test_games": int(len(test)),
        "test_size": float(test_size),
        "random_state": int(random_state),
        "warning": None if len(test) >= 200 else "Holdout is small; metrics may be unstable.",
    }

    predictions.to_csv(output_dir / "predictions.csv", index=False)
    comparison.to_csv(output_dir / "strategy_comparison.csv", index=False)
    write_comparison_summary(comparison, str(output_dir / "comparison_summary.md"), holdout_games=len(test))
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, sort_keys=True)
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, sort_keys=True)
    return metrics


def _prepared_strategy_probabilities(test_frame) -> dict[str, dict[str, object]]:
    higher_win_pct_home = np.where(
        test_frame["home_w_pct"].fillna(-1) >= test_frame["away_w_pct"].fillna(-1),
        1.0,
        0.0,
    )
    return {
        "bet_higher_win_pct_else_home": {
            "description": "Choose the team with the higher pregame win percentage; choose home on ties or missing values.",
            "deployable": True,
            "probabilities": higher_win_pct_home,
        }
    }
