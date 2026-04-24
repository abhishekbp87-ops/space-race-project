from __future__ import annotations

import argparse
from pathlib import Path

try:
    from src.clean import clean_file
    from src.ingest import DEFAULT_RAW_PATH, ingest_csv
except ImportError:
    from clean import clean_file
    from ingest import DEFAULT_RAW_PATH, ingest_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Space Race pipeline end-to-end.")
    parser.add_argument(
        "--raw-input",
        type=Path,
        default=DEFAULT_RAW_PATH,
        help="Path to the raw missions CSV file.",
    )
    parser.add_argument(
        "--use-sample",
        action="store_true",
        help="Generate and use the rich synthetic dataset if the main dataset is missing.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    ingest_csv(args.raw_input, use_sample=args.use_sample)
    clean_file(auto_ingest=False)
    print("Pipeline complete. Clean dataset is ready for the dashboard.")


if __name__ == "__main__":
    main()
