from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from nba_prediction.data import load_games
from nba_prediction.features import FeatureConfig, build_modeling_frame, feature_columns


def predict_home_win_probabilities(
    data_path: str | Path,
    model_path: str | Path,
    output_path: str | Path,
    rolling_window: int = 5,
) -> pd.DataFrame:
    games = load_games(data_path)
    modeling_frame = build_modeling_frame(games, FeatureConfig(rolling_window=rolling_window))
    features = feature_columns(modeling_frame)

    model = joblib.load(model_path)
    probabilities = model.predict_proba(modeling_frame[features])[:, 1]

    predictions = modeling_frame[["game_id", "game_date", "season", "home_team", "away_team"]].copy()
    predictions["home_win_probability"] = probabilities
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)
    return predictions
