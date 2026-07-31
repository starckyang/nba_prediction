from __future__ import annotations

import argparse
from pathlib import Path

from nba_prediction.predict import predict_home_win_probabilities


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate NBA home-win probabilities from a saved model.")
    parser.add_argument("--data", required=True, help="Path to raw game-level CSV.")
    parser.add_argument("--model", required=True, help="Path to a fitted .joblib model.")
    parser.add_argument("--output", default="artifacts/new_predictions.csv", help="Prediction CSV path.")
    parser.add_argument("--rolling-window", type=int, default=5, help="Prior-game rolling window for team features.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictions = predict_home_win_probabilities(
        data_path=Path(args.data),
        model_path=Path(args.model),
        output_path=Path(args.output),
        rolling_window=args.rolling_window,
    )
    print(predictions.tail().to_string(index=False))


if __name__ == "__main__":
    main()
