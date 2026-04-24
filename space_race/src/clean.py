from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "missions.parquet"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "missions_clean.parquet"
DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "space_missions.csv"
LOGGER = logging.getLogger(__name__)

try:
    from src.ingest import ingest_csv
except ImportError:
    from ingest import ingest_csv


def configure_logging() -> None:
    """Configure a simple CLI logger."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _normalize_price(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    cleaned = (
        series.astype(str)
        .str.replace(r"[^0-9.]+", "", regex=True)
        .replace({"": pd.NA, "nan": pd.NA})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def normalize_mission_status(value: object) -> str:
    """Collapse mission status values into a small analysis-ready taxonomy."""
    if pd.isna(value):
        return "Failure"

    status = str(value).strip().lower()
    if "prelaunch" in status or "ground" in status or "pad" in status:
        return "Prelaunch Failure"
    if "partial" in status:
        return "Partial Failure"
    if "success" in status:
        return "Success"
    if "fail" in status or "loss" in status or "destroy" in status:
        return "Failure"
    return "Failure"


def clean_missions(df: pd.DataFrame) -> pd.DataFrame:
    """Apply data cleaning rules to the ingested missions dataset."""
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates(subset=["Rocket", "Date", "Mission"]).reset_index(
        drop=True
    )

    cleaned["MissionStatus"] = cleaned["MissionStatus"].apply(normalize_mission_status)
    cleaned["Price"] = _normalize_price(cleaned["Price"])

    company_medians = cleaned.groupby("Company")["Price"].transform("median")
    overall_median = cleaned["Price"].median()
    cleaned["Price"] = cleaned["Price"].fillna(company_medians).fillna(overall_median)

    cleaned["is_space_race"] = cleaned["year"].between(1957, 1975, inclusive="both")
    cleaned["decade"] = (cleaned["year"] // 10 * 10).astype(str) + "s"
    return cleaned


def clean_file(
    input_path: Path | str = DEFAULT_INPUT_PATH,
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    auto_ingest: bool = False,
    raw_path: Path | str = DEFAULT_RAW_PATH,
    use_sample: bool = False,
) -> pd.DataFrame:
    """Load a processed dataset, clean it, and persist the result."""
    configure_logging()
    input_path = Path(input_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    raw_path = Path(raw_path).expanduser().resolve()

    if not input_path.exists():
        if auto_ingest:
            LOGGER.warning(
                "Processed input not found at %s. Running ingestion first.",
                input_path,
            )
            ingest_csv(raw_path, input_path, use_sample=use_sample)
        else:
            raise FileNotFoundError(
                "\n".join(
                    [
                        f"Input dataset not found at {input_path}",
                        "Run ingestion first or enable auto-ingest.",
                        "Examples:",
                        "  python src/ingest.py",
                        "  python src/clean.py --auto-ingest",
                        "  python src/clean.py --auto-ingest --raw-input data/raw/space_missions.csv",
                    ]
                )
            )

    if input_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(input_path)
    else:
        df = pd.read_csv(input_path, parse_dates=["Date"])

    LOGGER.info("Starting cleaning using %s", input_path)
    cleaned = clean_missions(df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(output_path, index=False)
    LOGGER.info("Saved %s cleaned rows to %s", len(cleaned), output_path)
    return cleaned


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Clean the processed missions dataset.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to the processed missions dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to the cleaned missions dataset.",
    )
    parser.add_argument(
        "--auto-ingest",
        action="store_true",
        help="Run ingestion automatically if the processed input file is missing.",
    )
    parser.add_argument(
        "--raw-input",
        type=Path,
        default=DEFAULT_RAW_PATH,
        help="Raw CSV path used when --auto-ingest is enabled.",
    )
    parser.add_argument(
        "--use-sample",
        action="store_true",
        help="Generate and use the rich synthetic dataset when auto-ingest is enabled and the raw dataset is missing.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    df = clean_file(
        args.input,
        args.output,
        auto_ingest=args.auto_ingest,
        raw_path=args.raw_input,
        use_sample=args.use_sample,
    )
    print(f"Cleaned {len(df):,} rows to {args.output}")


if __name__ == "__main__":
    main()
