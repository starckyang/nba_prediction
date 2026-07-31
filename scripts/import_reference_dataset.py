from __future__ import annotations

import argparse
from pathlib import Path

from nba_prediction.reference_data import convert_reference_sqlite_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert reference SQLite data into this project's prepared schema.")
    parser.add_argument("--sqlite", default="data/raw/reference/dataset.sqlite", help="Path to reference SQLite file.")
    parser.add_argument("--table", default="dataset_2012-26", help="Reference SQLite table name.")
    parser.add_argument(
        "--output",
        default="data/processed/reference_dataset_2012_26.csv",
        help="Converted prepared modeling dataset path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    converted = convert_reference_sqlite_dataset(
        sqlite_path=Path(args.sqlite),
        output_path=Path(args.output),
        table_name=args.table,
    )
    print(f"Wrote {len(converted):,} rows to {args.output}")


if __name__ == "__main__":
    main()
