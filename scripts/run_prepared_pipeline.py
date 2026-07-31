from __future__ import annotations

import argparse
import json
from pathlib import Path

from nba_prediction.prepared_pipeline import run_prepared_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run models on a prepared game-level modeling dataset.")
    parser.add_argument("--data", default="data/processed/reference_dataset_2012_26.csv")
    parser.add_argument("--output-dir", default="artifacts/reference")
    parser.add_argument("--model-dir", default="models/reference")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--no-persist-models", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = run_prepared_pipeline(
        data_path=Path(args.data),
        output_dir=Path(args.output_dir),
        model_dir=Path(args.model_dir),
        test_size=args.test_size,
        random_state=args.random_state,
        persist_models=not args.no_persist_models,
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
