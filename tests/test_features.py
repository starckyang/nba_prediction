import pandas as pd

from nba_prediction.data import load_games
from nba_prediction.features import FeatureConfig, build_modeling_frame, feature_columns


def test_feature_engineering_uses_only_prior_games():
    games = load_games("data/sample/games.csv")
    frame = build_modeling_frame(games, FeatureConfig(rolling_window=3, min_periods=1))

    lakers_home_game = frame.loc[frame["game_id"] == "2022_008"].iloc[0]
    prior_lakers_points = (109 + 104) / 2

    assert lakers_home_game["home_prior_points_for_mean_3"] == prior_lakers_points
    assert lakers_home_game["home_prior_points_for_mean_3"] != 102
    assert lakers_home_game["home_prior_win_mean_3"] == 0


def test_modeling_frame_has_target_and_numeric_features():
    games = load_games("data/sample/games.csv")
    frame = build_modeling_frame(games)
    cols = feature_columns(frame)

    assert "home_win" in frame.columns
    assert len(cols) > 0
    assert pd.api.types.is_integer_dtype(frame["home_win"])
