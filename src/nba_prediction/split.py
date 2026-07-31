from __future__ import annotations

import pandas as pd


def time_based_train_test_split(
    frame: pd.DataFrame,
    date_column: str = "game_date",
    test_size: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split chronologically, preserving future games as the test set."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    sort_columns = [date_column]
    if "game_id" in frame.columns:
        sort_columns.append("game_id")
    ordered = frame.sort_values(sort_columns).reset_index(drop=True)
    split_index = int(len(ordered) * (1 - test_size))
    split_index = min(max(split_index, 1), len(ordered) - 1)
    train = ordered.iloc[:split_index].copy()
    test = ordered.iloc[split_index:].copy()
    if train[date_column].max() > test[date_column].min():
        raise ValueError("Time split failed: training data extends beyond test data.")
    return train, test
