from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


POST_GAME_OR_BETTING_COLUMNS = {"Score", "OU", "OU-Cover"}
METADATA_COLUMNS = {"home_team", "away_team", "game_date", "season", "home_win"}


def convert_reference_sqlite_dataset(
    sqlite_path: str | Path,
    output_path: str | Path,
    table_name: str = "dataset_2012-26",
) -> pd.DataFrame:
    """Convert the reference repo's prepared SQLite table into this project's schema."""
    sqlite_path = Path(sqlite_path)
    if not sqlite_path.exists():
        raise FileNotFoundError(f"Reference SQLite file not found: {sqlite_path}")

    with sqlite3.connect(sqlite_path) as connection:
        raw = pd.read_sql_query(f'SELECT * FROM "{table_name}"', connection)

    converted = _convert_reference_frame(raw)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    converted.to_csv(output_path, index=False)
    return converted


def load_prepared_modeling_data(path: str | Path) -> tuple[pd.DataFrame, list[str]]:
    frame = pd.read_csv(path, parse_dates=["game_date"])
    missing = METADATA_COLUMNS.difference(frame.columns)
    if missing:
        missing_cols = ", ".join(sorted(missing))
        raise ValueError(f"Prepared modeling data is missing required columns: {missing_cols}")

    feature_cols = [
        col
        for col in frame.columns
        if col not in METADATA_COLUMNS and pd.api.types.is_numeric_dtype(frame[col])
    ]
    if not feature_cols:
        raise ValueError("Prepared modeling data has no numeric feature columns.")
    return frame.sort_values(["game_date", "home_team", "away_team"]).reset_index(drop=True), feature_cols


def _convert_reference_frame(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.copy()
    raw["game_date"] = pd.to_datetime(raw["Date"], errors="raise")
    raw["season"] = raw["game_date"].dt.year.where(raw["game_date"].dt.month >= 10, raw["game_date"].dt.year - 1)
    raw["home_team"] = raw["TEAM_NAME"]
    raw["away_team"] = raw["TEAM_NAME.1"]
    raw["home_win"] = raw["Home-Team-Win"].astype(int)

    metadata = raw[["game_date", "season", "home_team", "away_team", "home_win"]].copy()
    feature_frames = []
    home_features = _paired_home_feature_columns(raw)
    for home_col in home_features:
        away_col = f"{home_col}.1"
        clean_name = _clean_feature_name(home_col)
        home_values = pd.to_numeric(raw[home_col], errors="coerce")
        away_values = pd.to_numeric(raw[away_col], errors="coerce")
        feature_frames.append(
            pd.DataFrame(
                {
                    f"home_{clean_name}": home_values,
                    f"away_{clean_name}": away_values,
                    f"diff_{clean_name}": home_values - away_values,
                }
            )
        )

    home_rest = pd.to_numeric(raw["Days-Rest-Home"], errors="coerce")
    away_rest = pd.to_numeric(raw["Days-Rest-Away"], errors="coerce")
    feature_frames.append(
        pd.DataFrame(
            {
                "home_days_rest": home_rest,
                "away_days_rest": away_rest,
                "diff_days_rest": home_rest - away_rest,
            }
        )
    )
    converted = pd.concat([metadata, *feature_frames], axis=1)
    converted = converted.dropna(subset=["home_team", "away_team", "home_win"])
    return converted.sort_values(["game_date", "home_team", "away_team"]).reset_index(drop=True)


def _paired_home_feature_columns(raw: pd.DataFrame) -> list[str]:
    excluded = {"index", "TEAM_NAME", "Date", "Home-Team-Win", *POST_GAME_OR_BETTING_COLUMNS}
    home_cols = []
    for col in raw.columns:
        if col in excluded or col.endswith(".1") or col.startswith("Days-Rest"):
            continue
        if f"{col}.1" in raw.columns and pd.api.types.is_numeric_dtype(raw[col]):
            home_cols.append(col)
    return home_cols


def _clean_feature_name(name: str) -> str:
    return name.lower().replace("-", "_").replace(".", "_")
