from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis import (  # noqa: E402
    cold_war_comparison,
    cumulative_launches,
    india_growth_analysis,
    launches_by_year,
    mission_outcome_breakdown,
    success_rate_by_country_decade,
    top_rockets_by_launches,
)


@pytest.fixture()
def synthetic_df() -> pd.DataFrame:
    records = []
    countries = [
        "USA",
        "USSR/Russia",
        "India",
        "USA",
        "USSR/Russia",
        "India",
        "USA",
        "USSR/Russia",
        "India",
        "USA",
        "USSR/Russia",
        "India",
        "USA",
        "USSR/Russia",
        "India",
        "USA",
        "USSR/Russia",
        "India",
        "USA",
        "India",
    ]
    years = [
        1958,
        1959,
        2001,
        1961,
        1965,
        2005,
        1969,
        1971,
        2010,
        1975,
        1974,
        2012,
        2000,
        2001,
        2014,
        2005,
        2008,
        2018,
        2020,
        2021,
    ]
    statuses = [
        "Success",
        "Failure",
        "Success",
        "Success",
        "Partial Failure",
        "Success",
        "Success",
        "Success",
        "Failure",
        "Failure",
        "Success",
        "Success",
        "Success",
        "Failure",
        "Success",
        "Success",
        "Success",
        "Prelaunch Failure",
        "Success",
        "Failure",
    ]

    for index in range(20):
        year = years[index]
        month = (index % 12) + 1
        date = pd.Timestamp(year=year, month=month, day=min((index % 28) + 1, 28))
        records.append(
            {
                "Company": ["NASA", "Roscosmos", "ISRO"][index % 3],
                "Location": "Test Site",
                "Date": date,
                "Time": "12:00",
                "Rocket": f"Rocket-{index % 5}",
                "Mission": "Apollo Crew Test" if countries[index] == "USA" and year < 1976 else f"Mission-{index}",
                "RocketStatus": "Active",
                "Price": 50 + index,
                "MissionStatus": statuses[index],
                "year": year,
                "month": month,
                "decade": f"{year // 10 * 10}s",
                "country": countries[index],
            }
        )
    return pd.DataFrame(records)


def test_launches_by_year_shape_and_columns(synthetic_df: pd.DataFrame) -> None:
    result = launches_by_year(synthetic_df)
    assert list(result.columns) == ["year", "country", "launch_count"]
    assert not result.empty
    assert result["launch_count"].gt(0).all()


def test_success_rate_and_outcomes_ranges(synthetic_df: pd.DataFrame) -> None:
    success = success_rate_by_country_decade(synthetic_df)
    outcomes = mission_outcome_breakdown(synthetic_df, country="USA")

    assert list(success.columns) == ["country", "decade", "total_launches", "success_rate"]
    assert success["success_rate"].between(0, 100).all()
    assert list(outcomes.columns) == ["MissionStatus", "count", "percentage"]
    assert pytest.approx(outcomes["percentage"].sum(), rel=1e-6) == 100.0


def test_top_rockets_and_cumulative_launches_outputs(synthetic_df: pd.DataFrame) -> None:
    rockets = top_rockets_by_launches(synthetic_df, n=3)
    cumulative = cumulative_launches(synthetic_df)

    assert list(rockets.columns) == ["Rocket", "launch_count", "success_rate"]
    assert len(rockets) <= 3
    assert rockets["success_rate"].between(0, 100).all()
    assert "cumulative_launches" in cumulative.columns
    assert cumulative["cumulative_launches"].ge(cumulative["launch_count"]).all()


def test_cold_war_and_india_growth_outputs(synthetic_df: pd.DataFrame) -> None:
    cold_war = cold_war_comparison(synthetic_df)
    india_growth = india_growth_analysis(synthetic_df)

    assert list(cold_war.columns) == [
        "country",
        "total_launches",
        "crewed_missions",
        "success_rate",
        "avg_launches_per_year",
    ]
    assert set(india_growth.keys()) == {"india_yearly", "comparison"}
    assert list(india_growth["india_yearly"].columns) == ["year", "launch_count", "success_rate"]
    assert list(india_growth["comparison"].columns) == [
        "year",
        "country",
        "launch_count",
        "success_rate",
    ]


def test_empty_dataframe_edge_case() -> None:
    empty_df = pd.DataFrame(
        columns=["year", "country", "MissionStatus", "Rocket", "Mission", "decade"]
    )

    assert launches_by_year(empty_df).empty
    assert success_rate_by_country_decade(empty_df).empty
    assert mission_outcome_breakdown(empty_df).empty
    assert top_rockets_by_launches(empty_df).empty
    assert cumulative_launches(empty_df).empty
    assert cold_war_comparison(empty_df).empty
    assert india_growth_analysis(empty_df)["india_yearly"].empty


def test_single_country_and_all_failures_edge_case(synthetic_df: pd.DataFrame) -> None:
    india_only = synthetic_df[synthetic_df["country"] == "India"].copy()
    india_only["MissionStatus"] = "Failure"

    success = success_rate_by_country_decade(india_only)
    outcomes = mission_outcome_breakdown(india_only, country="India")

    assert success["country"].eq("India").all()
    assert success["success_rate"].eq(0).all()
    assert outcomes["MissionStatus"].tolist() == ["Failure"]
    assert outcomes["percentage"].iloc[0] == 100.0

