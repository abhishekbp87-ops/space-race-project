from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "missions_clean.parquet"
SUCCESS_STATUS = "Success"
MAJOR_COUNTRIES = ("USA", "USSR/Russia", "India")
CREWED_PATTERN = re.compile(
    r"\b(apollo|gemini|mercury|soyuz|voskhod|vostok|crew|gaganyaan)\b",
    re.IGNORECASE,
)


def _require_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = sorted(set(columns).difference(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def _empty_frame(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=columns)


def launches_by_year(df: pd.DataFrame) -> pd.DataFrame:
    """Yearly launch counts grouped by country."""
    _require_columns(df, ["year", "country"])
    if df.empty:
        return _empty_frame(["year", "country", "launch_count"])

    result = (
        df.groupby(["year", "country"], dropna=False)
        .size()
        .reset_index(name="launch_count")
        .sort_values(["year", "country"])
        .reset_index(drop=True)
    )
    return result


def success_rate_by_country_decade(df: pd.DataFrame) -> pd.DataFrame:
    """Success percentage grouped by country and decade."""
    _require_columns(df, ["country", "decade", "MissionStatus"])
    if df.empty:
        return _empty_frame(["country", "decade", "total_launches", "success_rate"])

    result = (
        df.assign(is_success=df["MissionStatus"].eq(SUCCESS_STATUS))
        .groupby(["country", "decade"], dropna=False)
        .agg(total_launches=("MissionStatus", "size"), success_rate=("is_success", "mean"))
        .reset_index()
    )
    result["success_rate"] = result["success_rate"] * 100
    return result.sort_values(["country", "decade"]).reset_index(drop=True)


def mission_outcome_breakdown(
    df: pd.DataFrame,
    country: str | None = None,
) -> pd.DataFrame:
    """Distribution of mission outcomes."""
    _require_columns(df, ["MissionStatus", "country"])
    subset = df if country is None else df[df["country"] == country]
    if subset.empty:
        return _empty_frame(["MissionStatus", "count", "percentage"])

    result = (
        subset.groupby("MissionStatus", dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .reset_index(drop=True)
    )
    result["percentage"] = (result["count"] / result["count"].sum()) * 100
    return result


def top_rockets_by_launches(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Top rockets with launch count and success rate."""
    _require_columns(df, ["Rocket", "MissionStatus"])
    if df.empty:
        return _empty_frame(["Rocket", "launch_count", "success_rate"])

    result = (
        df.assign(is_success=df["MissionStatus"].eq(SUCCESS_STATUS))
        .groupby("Rocket", dropna=False)
        .agg(launch_count=("Rocket", "size"), success_rate=("is_success", "mean"))
        .reset_index()
    )
    result["success_rate"] = result["success_rate"] * 100
    return (
        result.sort_values(["launch_count", "success_rate"], ascending=[False, False])
        .head(n)
        .reset_index(drop=True)
    )


def cumulative_launches(df: pd.DataFrame) -> pd.DataFrame:
    """Cumulative launches per country over time."""
    yearly = launches_by_year(df)
    if yearly.empty:
        return _empty_frame(["year", "country", "launch_count", "cumulative_launches"])

    yearly["cumulative_launches"] = yearly.groupby("country")["launch_count"].cumsum()
    return yearly


def _is_crewed(mission: object) -> bool:
    if pd.isna(mission):
        return False
    return bool(CREWED_PATTERN.search(str(mission)))


def cold_war_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Compare USA vs USSR/Russia during 1957-1975."""
    _require_columns(df, ["year", "country", "Mission", "MissionStatus"])
    subset = df[
        df["country"].isin(["USA", "USSR/Russia"])
        & df["year"].between(1957, 1975, inclusive="both")
    ].copy()
    if subset.empty:
        return _empty_frame(
            [
                "country",
                "total_launches",
                "crewed_missions",
                "success_rate",
                "avg_launches_per_year",
            ]
        )

    window_years = 1975 - 1957 + 1
    subset["is_success"] = subset["MissionStatus"].eq(SUCCESS_STATUS)
    subset["is_crewed"] = subset["Mission"].apply(_is_crewed)

    result = (
        subset.groupby("country")
        .agg(
            total_launches=("country", "size"),
            crewed_missions=("is_crewed", "sum"),
            success_rate=("is_success", "mean"),
        )
        .reset_index()
    )
    result["success_rate"] = result["success_rate"] * 100
    result["avg_launches_per_year"] = result["total_launches"] / window_years
    return result.sort_values("country").reset_index(drop=True)


def india_growth_analysis(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """India growth post-2000 with yearly trends and peer comparison."""
    _require_columns(df, ["year", "country", "MissionStatus"])
    subset = df[df["year"] >= 2000].copy()
    if subset.empty:
        empty_yearly = _empty_frame(["year", "launch_count", "success_rate"])
        empty_comparison = _empty_frame(["year", "country", "launch_count", "success_rate"])
        return {"india_yearly": empty_yearly, "comparison": empty_comparison}

    subset["is_success"] = subset["MissionStatus"].eq(SUCCESS_STATUS)
    india_yearly = (
        subset[subset["country"] == "India"]
        .groupby("year")
        .agg(launch_count=("country", "size"), success_rate=("is_success", "mean"))
        .reset_index()
    )
    if not india_yearly.empty:
        india_yearly["success_rate"] = india_yearly["success_rate"] * 100

    comparison = (
        subset[subset["country"].isin(["India", "USA", "USSR/Russia"])]
        .groupby(["year", "country"])
        .agg(launch_count=("country", "size"), success_rate=("is_success", "mean"))
        .reset_index()
    )
    if not comparison.empty:
        comparison["success_rate"] = comparison["success_rate"] * 100

    return {"india_yearly": india_yearly, "comparison": comparison}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run core Space Race analyses.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the cleaned missions dataset.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    df = pd.read_parquet(args.input)

    print("Launches by year")
    print(launches_by_year(df).head(10).to_string(index=False))
    print("\nCold War comparison")
    print(cold_war_comparison(df).to_string(index=False))
    print("\nTop rockets")
    print(top_rockets_by_launches(df).to_string(index=False))


if __name__ == "__main__":
    main()

