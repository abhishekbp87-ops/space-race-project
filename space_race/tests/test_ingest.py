from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingest import (  # noqa: E402
    REQUIRED_COLUMNS,
    build_clean_dataset,
    classify_country,
    create_sample_dataset,
    enrich_dataframe,
)


def test_create_sample_dataset_generates_rich_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "space_missions_sample.csv"
    generated_path = create_sample_dataset(csv_path, rows=720)

    assert generated_path.exists()

    df = pd.read_csv(generated_path)
    assert len(df) >= 500
    assert REQUIRED_COLUMNS.issubset(df.columns)
    assert {"country", "year", "month", "decade", "is_space_race"}.issubset(df.columns)
    assert df["year"].min() == 1957
    assert df["year"].max() == 2020
    assert df["Rocket"].nunique() >= 40


def test_country_classification_lookup_handles_special_cases() -> None:
    assert classify_country("Baikonur Cosmodrome, Kazakhstan") == "USSR/Russia"
    assert classify_country("Plesetsk Cosmodrome, Russia") == "USSR/Russia"
    assert classify_country("Cape Canaveral, Florida, USA") == "USA"
    assert classify_country("Sea Launch Odyssey, Sea Launch") == "International"
    assert classify_country("Launch Complex 1, Mahia, New Zealand") == "USA"


def test_enrich_and_clean_preserve_expected_fields() -> None:
    raw_df = pd.DataFrame(
        [
            {
                "Company": "NASA",
                "Location": "Cape Canaveral, Florida, USA",
                "Date": "1969-07-16",
                "Time": "13:32",
                "Rocket": "Saturn V",
                "Mission": "Apollo 11",
                "RocketStatus": "Retired",
                "Price": None,
                "MissionStatus": "Success",
            },
            {
                "Company": "NASA",
                "Location": "Cape Canaveral, Florida, USA",
                "Date": "1969-07-16",
                "Time": "13:32",
                "Rocket": "Saturn V",
                "Mission": "Apollo 11",
                "RocketStatus": "Retired",
                "Price": 185.0,
                "MissionStatus": "Failure",
            },
            {
                "Company": "NASA",
                "Location": "Cape Canaveral, Florida, USA",
                "Date": "1969-11-14",
                "Time": "16:22",
                "Rocket": "Saturn V",
                "Mission": "Apollo 12",
                "RocketStatus": "Retired",
                "Price": 185.0,
                "MissionStatus": "Success",
            },
        ]
    )

    enriched = enrich_dataframe(raw_df)
    cleaned = build_clean_dataset(enriched)

    assert "country" in enriched.columns
    assert "is_space_race" in enriched.columns
    assert len(cleaned) == 2
    assert cleaned["Price"].notna().all()
    assert cleaned["MissionStatus"].eq("Success").all()
