from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nba_prediction.data import available_team_stat_pairs


@dataclass(frozen=True)
class FeatureConfig:
    rolling_window: int = 5
    min_periods: int = 2


BASE_HISTORY_COLUMNS = ["points_for", "points_against", "point_diff", "win"]


def build_modeling_frame(games: pd.DataFrame, config: FeatureConfig | None = None) -> pd.DataFrame:
    """Build one leakage-safe modeling row per game.

    Team strength features are shifted before rolling, so the current game's
    result and box-score values are never available to its predictors.
    """
    config = config or FeatureConfig()
    games = games.sort_values(["game_date", "game_id"]).reset_index(drop=True).copy()
    games["home_win"] = (games["home_score"] > games["away_score"]).astype(int)

    team_games = _to_team_game_frame(games)
    team_games = _add_prior_team_features(team_games, config)
    features = _merge_home_away_features(games, team_games)
    return features.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def feature_columns(modeling_frame: pd.DataFrame) -> list[str]:
    excluded = {
        "game_id",
        "game_date",
        "season",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "home_win",
    }
    return [
        col
        for col in modeling_frame.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(modeling_frame[col])
    ]


def _to_team_game_frame(games: pd.DataFrame) -> pd.DataFrame:
    stat_pairs = available_team_stat_pairs(games)
    records: list[dict[str, object]] = []
    for row in games.itertuples(index=False):
        common = {
            "game_id": row.game_id,
            "game_date": row.game_date,
            "season": row.season,
        }
        home_record = {
            **common,
            "team": row.home_team,
            "opponent": row.away_team,
            "is_home": 1,
            "points_for": row.home_score,
            "points_against": row.away_score,
            "win": int(row.home_score > row.away_score),
        }
        away_record = {
            **common,
            "team": row.away_team,
            "opponent": row.home_team,
            "is_home": 0,
            "points_for": row.away_score,
            "points_against": row.home_score,
            "win": int(row.away_score > row.home_score),
        }
        for stat_name, (home_col, away_col) in stat_pairs.items():
            home_record[stat_name] = getattr(row, home_col)
            away_record[stat_name] = getattr(row, away_col)
        home_record["point_diff"] = home_record["points_for"] - home_record["points_against"]
        away_record["point_diff"] = away_record["points_for"] - away_record["points_against"]
        records.extend([home_record, away_record])

    return pd.DataFrame.from_records(records).sort_values(["team", "game_date", "game_id"])


def _add_prior_team_features(team_games: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    team_games = team_games.copy()
    optional_stats = [
        col
        for col in ["field_goal_pct", "three_point_pct", "free_throw_pct", "rebounds", "assists", "turnovers"]
        if col in team_games.columns
    ]
    history_columns = BASE_HISTORY_COLUMNS + optional_stats

    grouped = team_games.groupby("team", group_keys=False)
    previous_dates = grouped["game_date"].shift(1)
    team_games["days_rest"] = (team_games["game_date"] - previous_dates).dt.days

    for col in history_columns:
        team_games[f"prior_{col}_mean_{config.rolling_window}"] = grouped[col].transform(
            lambda values: values.shift(1).rolling(config.rolling_window, min_periods=config.min_periods).mean()
        )
        team_games[f"prior_{col}_season_mean"] = grouped[col].transform(
            lambda values: values.shift(1).expanding(config.min_periods).mean()
        )

    team_games["games_played_before"] = grouped.cumcount()
    return team_games


def _merge_home_away_features(games: pd.DataFrame, team_games: pd.DataFrame) -> pd.DataFrame:
    prior_cols = [
        col
        for col in team_games.columns
        if col.startswith("prior_") or col in {"days_rest", "games_played_before"}
    ]
    compact = team_games[["game_id", "team", "is_home", *prior_cols]]

    home = compact[compact["is_home"] == 1].drop(columns=["is_home"])
    away = compact[compact["is_home"] == 0].drop(columns=["is_home"])
    home = home.rename(columns={col: f"home_{col}" for col in prior_cols})
    away = away.rename(columns={col: f"away_{col}" for col in prior_cols})

    merged = games.merge(home, left_on=["game_id", "home_team"], right_on=["game_id", "team"], how="left")
    merged = merged.drop(columns=["team"])
    merged = merged.merge(away, left_on=["game_id", "away_team"], right_on=["game_id", "team"], how="left")
    merged = merged.drop(columns=["team"])

    for col in prior_cols:
        home_col = f"home_{col}"
        away_col = f"away_{col}"
        if home_col in merged.columns and away_col in merged.columns:
            merged[f"diff_{col}"] = merged[home_col] - merged[away_col]

    merged["home_win"] = (merged["home_score"] > merged["away_score"]).astype(int)
    merged["neutral_site"] = 0
    numeric_cols = merged.select_dtypes(include=[np.number]).columns
    merged[numeric_cols] = merged[numeric_cols].replace([np.inf, -np.inf], np.nan)
    return merged
