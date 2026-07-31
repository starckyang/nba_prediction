from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "game_id",
    "game_date",
    "season",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
}


OPTIONAL_TEAM_STAT_PAIRS = {
    "field_goal_pct": ("home_field_goal_pct", "away_field_goal_pct"),
    "three_point_pct": ("home_three_point_pct", "away_three_point_pct"),
    "free_throw_pct": ("home_free_throw_pct", "away_free_throw_pct"),
    "rebounds": ("home_rebounds", "away_rebounds"),
    "assists": ("home_assists", "away_assists"),
    "turnovers": ("home_turnovers", "away_turnovers"),
}


def load_games(path: str | Path) -> pd.DataFrame:
    """Load a raw game-level CSV and validate the minimum modeling schema."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raw game data not found: {path}")

    games = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(games.columns)
    if missing:
        missing_cols = ", ".join(sorted(missing))
        raise ValueError(f"Raw game data is missing required columns: {missing_cols}")

    games = games.copy()
    games["game_date"] = pd.to_datetime(games["game_date"], errors="raise")
    numeric_columns = ["home_score", "away_score"]
    for home_col, away_col in OPTIONAL_TEAM_STAT_PAIRS.values():
        numeric_columns.extend([col for col in (home_col, away_col) if col in games.columns])
    for col in numeric_columns:
        games[col] = pd.to_numeric(games[col], errors="coerce")

    if games["game_id"].duplicated().any():
        duplicated = games.loc[games["game_id"].duplicated(), "game_id"].head().tolist()
        raise ValueError(f"Duplicate game_id values found: {duplicated}")

    return games.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def available_team_stat_pairs(games: pd.DataFrame) -> dict[str, tuple[str, str]]:
    """Return optional home/away stat pairs present in a loaded dataset."""
    return {
        stat: cols
        for stat, cols in OPTIONAL_TEAM_STAT_PAIRS.items()
        if cols[0] in games.columns and cols[1] in games.columns
    }
