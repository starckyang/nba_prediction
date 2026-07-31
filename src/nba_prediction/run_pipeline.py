from __future__ import annotations

import argparse
import json
from pathlib import Path

from nba_prediction.pipeline import run_research_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NBA game outcome prediction research pipeline.")
    parser.add_argument("--data", default="data/sample/games.csv", help="Path to raw game-level CSV.")
    parser.add_argument("--output-dir", default="artifacts", help="Directory for metrics and comparison outputs.")
    parser.add_argument("--model-dir", default="models", help="Directory for fitted model artifacts.")
    parser.add_argument("--rolling-window", type=int, default=5, help="Prior-game rolling window for team features.")
    parser.add_argument("--test-size", type=float, default=0.25, help="Chronological holdout fraction.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducible models.")
    parser.add_argument("--no-persist-models", action="store_true", help="Do not write fitted model files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = run_research_pipeline(
        data_path=Path(args.data),
        output_dir=Path(args.output_dir),
        model_dir=Path(args.model_dir),
        rolling_window=args.rolling_window,
        test_size=args.test_size,
        random_state=args.random_state,
        persist_models=not args.no_persist_models,
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
