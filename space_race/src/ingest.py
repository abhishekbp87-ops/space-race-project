from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "space_missions.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "missions.parquet"
DEFAULT_CLEAN_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "missions_clean.parquet"
SAMPLE_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "space_missions_sample.csv"
DEFAULT_ROWS = 960
REQUIRED_COLUMNS = {
    "Company",
    "Location",
    "Date",
    "Time",
    "Rocket",
    "Mission",
    "RocketStatus",
    "Price",
    "MissionStatus",
}
COUNTRY_LOOKUP = [
    ("Sea Launch", "International"),
    ("New Zealand", "USA"),
    ("Kazakhstan", "USSR/Russia"),
    ("Russia", "USSR/Russia"),
    ("USA", "USA"),
    ("China", "China"),
    ("Japan", "Japan"),
    ("France", "Europe"),
    ("India", "India"),
    ("Brazil", "Brazil"),
]
STATUS_WEIGHTS = {
    "1957-1965": {"Success": 0.55, "Partial Failure": 0.12, "Failure": 0.25, "Prelaunch Failure": 0.08},
    "1966-1980": {"Success": 0.72, "Partial Failure": 0.10, "Failure": 0.14, "Prelaunch Failure": 0.04},
    "1981-2000": {"Success": 0.85, "Partial Failure": 0.06, "Failure": 0.07, "Prelaunch Failure": 0.02},
    "2001-2020": {"Success": 0.94, "Partial Failure": 0.03, "Failure": 0.02, "Prelaunch Failure": 0.01},
}
MAJOR_COUNTRIES = ("USSR/Russia", "USA", "China", "Europe", "India", "Japan", "International", "Brazil")
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CompanyProfile:
    name: str
    country: str
    weight: float
    start_year: int
    end_year: int
    locations: tuple[str, ...]
    rockets: tuple[str, ...]
    mission_prefixes: tuple[str, ...]


COMPANY_PROFILES: tuple[CompanyProfile, ...] = (
    CompanyProfile(
        name="RVSN USSR",
        country="USSR/Russia",
        weight=0.35,
        start_year=1957,
        end_year=1991,
        locations=(
            "Baikonur Cosmodrome, Kazakhstan",
            "Plesetsk Cosmodrome, Russia",
            "Kapustin Yar, Russia",
        ),
        rockets=(
            "Sputnik",
            "R-7 Semyorka",
            "Vostok-K",
            "Voskhod",
            "Molniya-M",
            "Soyuz-U",
            "Soyuz-FG",
            "Soyuz-2.1a",
            "Proton-K",
            "Proton-M",
            "Zenit-2",
            "Tsyklon-2",
            "N1",
            "Energia",
            "Rokot",
            "Strela",
        ),
        mission_prefixes=("Sputnik", "Luna", "Vostok", "Voskhod", "Soyuz", "Salyut", "Kosmos", "Molniya"),
    ),
    CompanyProfile(
        name="NASA",
        country="USA",
        weight=0.20,
        start_year=1958,
        end_year=2020,
        locations=(
            "Cape Canaveral, Florida, USA",
            "Kennedy Space Center, Florida, USA",
            "Vandenberg, California, USA",
            "Wallops Flight Facility, Virginia, USA",
        ),
        rockets=(
            "Redstone",
            "Atlas LV-3B",
            "Titan II GLV",
            "Saturn I",
            "Saturn IB",
            "Saturn V",
            "Atlas-Agena",
            "Delta II",
            "Delta IV Heavy",
            "Atlas V",
            "Space Shuttle",
            "Minotaur I",
        ),
        mission_prefixes=("Mercury", "Gemini", "Apollo", "Explorer", "Pioneer", "Voyager", "STS", "Atlas"),
    ),
    CompanyProfile(
        name="CASC",
        country="China",
        weight=0.12,
        start_year=1970,
        end_year=2020,
        locations=(
            "Jiuquan Satellite Launch Center, China",
            "Xichang Satellite Launch Center, China",
            "Taiyuan Satellite Launch Center, China",
            "Wenchang Spacecraft Launch Site, China",
        ),
        rockets=(
            "Long March 1",
            "Long March 2C",
            "Long March 2D",
            "Long March 2F",
            "Long March 3A",
            "Long March 3B",
            "Long March 4B",
            "Long March 5",
            "Long March 6",
            "Long March 7",
            "Long March 11",
        ),
        mission_prefixes=("Shenzhou", "Chang'e", "Tianzhou", "Yaogan", "Gaofen", "Long March Test"),
    ),
    CompanyProfile(
        name="Arianespace",
        country="Europe",
        weight=0.08,
        start_year=1979,
        end_year=2020,
        locations=("Guiana Space Centre, Kourou, France",),
        rockets=("Ariane 1", "Ariane 2", "Ariane 3", "Ariane 4", "Ariane 5", "Soyuz-ST", "Vega"),
        mission_prefixes=("Ariane Flight", "Galileo", "Eutelsat", "ATV", "Helios", "Intelsat"),
    ),
    CompanyProfile(
        name="SpaceX",
        country="USA",
        weight=0.07,
        start_year=2006,
        end_year=2020,
        locations=(
            "Cape Canaveral, Florida, USA",
            "Kennedy Space Center, Florida, USA",
            "Vandenberg, California, USA",
        ),
        rockets=("Falcon 1", "Falcon 9", "Falcon Heavy"),
        mission_prefixes=("Starlink", "CRS", "Crew Dragon", "Transporter", "Iridium NEXT", "SES"),
    ),
    CompanyProfile(
        name="ISRO",
        country="India",
        weight=0.05,
        start_year=1969,
        end_year=2020,
        locations=("Satish Dhawan Space Centre, Sriharikota, India",),
        rockets=("SLV-3", "ASLV", "PSLV-G", "PSLV-CA", "PSLV-XL", "GSLV Mk I", "GSLV Mk II", "GSLV Mk III"),
        mission_prefixes=("PSLV-C", "GSLV-F", "Chandrayaan", "Cartosat", "RISAT", "Mars Orbiter"),
    ),
    CompanyProfile(
        name="JAXA",
        country="Japan",
        weight=0.04,
        start_year=1970,
        end_year=2020,
        locations=("Tanegashima Space Center, Japan", "Uchinoura Space Center, Japan"),
        rockets=("Lambda 4S", "Mu-3SII", "H-I", "H-II", "H-IIA", "H-IIB", "Epsilon"),
        mission_prefixes=("H-IIA F", "HTV", "Hayabusa", "Akatsuki", "IGS", "Epsilon Flight"),
    ),
    CompanyProfile(
        name="Roscosmos",
        country="USSR/Russia",
        weight=0.04,
        start_year=1992,
        end_year=2020,
        locations=(
            "Baikonur Cosmodrome, Kazakhstan",
            "Plesetsk Cosmodrome, Russia",
            "Vostochny Cosmodrome, Russia",
        ),
        rockets=("Soyuz-2.1b", "Soyuz-ST-A", "Proton-M", "Angara A5", "Dnepr"),
        mission_prefixes=("Soyuz MS", "Progress M", "GLONASS", "Angara Test", "Fregat", "Kosmos"),
    ),
    CompanyProfile(
        name="ESA",
        country="Europe",
        weight=0.03,
        start_year=1975,
        end_year=2020,
        locations=("Guiana Space Centre, Kourou, France",),
        rockets=("Ariane 4", "Ariane 5", "Vega", "Soyuz-ST"),
        mission_prefixes=("ExoMars", "BepiColombo", "Cluster", "Sentinel", "Rosetta", "Copernicus"),
    ),
    CompanyProfile(
        name="Others",
        country="International",
        weight=0.02,
        start_year=1965,
        end_year=2020,
        locations=(
            "Sea Launch Odyssey, Sea Launch",
            "Alcantara Launch Center, Brazil",
            "Launch Complex 1, Mahia, New Zealand",
        ),
        rockets=("Zenit-3SL", "VLS-1", "Electron", "Pegasus XL", "Delta II"),
        mission_prefixes=("Sea Launch", "VLS", "Rocket Lab", "Pegasus", "Commercial Demo"),
    ),
)
ACTIVE_ROCKETS = {
    "Falcon 9",
    "Falcon Heavy",
    "PSLV-CA",
    "PSLV-XL",
    "GSLV Mk II",
    "GSLV Mk III",
    "Long March 3B",
    "Long March 5",
    "Long March 6",
    "Long March 7",
    "Long March 11",
    "H-IIA",
    "H-IIB",
    "Soyuz-2.1a",
    "Soyuz-2.1b",
    "Soyuz-ST-A",
    "Proton-M",
    "Angara A5",
    "Atlas V",
    "Delta IV Heavy",
    "Minotaur I",
    "Electron",
    "Ariane 5",
    "Soyuz-ST",
    "Vega",
}


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def validate_schema(columns: Iterable[str]) -> None:
    missing = sorted(REQUIRED_COLUMNS.difference(columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def classify_country(location: object) -> str:
    if pd.isna(location):
        return "Other"

    location_text = str(location)
    for token, country in COUNTRY_LOOKUP:
        if token.lower() in location_text.lower():
            return country
    return "Other"


def _allocate_company_counts(total_rows: int) -> dict[str, int]:
    exact_counts = {profile.name: total_rows * profile.weight for profile in COMPANY_PROFILES}
    return _allocate_weighted_counts(exact_counts, total_rows)


def _allocate_weighted_counts(exact_counts: dict[str, float], total_count: int) -> dict[str, int]:
    floored = {name: int(value) for name, value in exact_counts.items()}
    remainder = total_count - sum(floored.values())
    if remainder <= 0:
        return floored

    ranked = sorted(
        exact_counts.items(),
        key=lambda item: item[1] - int(item[1]),
        reverse=True,
    )
    for name, _ in ranked[:remainder]:
        floored[name] += 1
    return floored


def _year_weight(profile: CompanyProfile, year: int) -> float:
    if year < profile.start_year or year > profile.end_year:
        return 0.0

    if profile.name == "RVSN USSR":
        if year <= 1960:
            return 0.5
        if year <= 1965:
            return 1.2
        if year <= 1975:
            return 2.3
        if year <= 1985:
            return 1.8
        return 1.0
    if profile.name == "NASA":
        if year <= 1962:
            return 0.6
        if year <= 1972:
            return 1.8
        if year <= 1985:
            return 1.2
        if year <= 2000:
            return 1.0
        return 0.8
    if profile.name == "CASC":
        if year <= 1980:
            return 0.3
        if year <= 2000:
            return 0.8
        if year <= 2010:
            return 1.4
        return 1.8
    if profile.name == "Arianespace":
        if year <= 1985:
            return 0.6
        if year <= 2005:
            return 1.2
        return 1.0
    if profile.name == "SpaceX":
        if year <= 2010:
            return 0.5
        if year <= 2015:
            return 1.3
        return 2.2
    if profile.name == "ISRO":
        if year <= 1980:
            return 0.3
        if year <= 2000:
            return 0.8
        return 1.7
    if profile.name == "JAXA":
        if year <= 1985:
            return 0.5
        if year <= 2000:
            return 0.9
        return 1.2
    if profile.name == "Roscosmos":
        if year <= 2000:
            return 0.9
        if year <= 2010:
            return 1.3
        return 1.1
    if profile.name == "ESA":
        if year <= 1990:
            return 0.6
        if year <= 2010:
            return 1.0
        return 1.1
    if profile.name == "Others":
        if year <= 1990:
            return 0.2
        if year <= 2005:
            return 0.5
        return 1.3
    return 1.0


def _sample_year(profile: CompanyProfile, rng: np.random.Generator) -> int:
    years = np.arange(profile.start_year, profile.end_year + 1)
    weights = np.array([_year_weight(profile, int(year)) for year in years], dtype=float)
    weights = weights / weights.sum()
    return int(rng.choice(years, p=weights))


def _era_bucket(year: int) -> str:
    if year <= 1965:
        return "1957-1965"
    if year <= 1980:
        return "1966-1980"
    if year <= 2000:
        return "1981-2000"
    return "2001-2020"


def _sample_status(year: int, rng: np.random.Generator) -> str:
    weights = STATUS_WEIGHTS[_era_bucket(year)]
    statuses = list(weights.keys())
    probabilities = list(weights.values())
    return str(rng.choice(statuses, p=probabilities))


def _rebalance_mission_statuses(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rebalanced = df.copy()
    rebalanced["parsed_date"] = pd.to_datetime(rebalanced["Date"], errors="coerce")
    rebalanced["year"] = rebalanced["parsed_date"].dt.year

    for era, weights in STATUS_WEIGHTS.items():
        start_year, end_year = map(int, era.split("-"))
        indices = rebalanced.index[rebalanced["year"].between(start_year, end_year)]
        if len(indices) == 0:
            continue

        counts = _allocate_weighted_counts(
            {status: len(indices) * probability for status, probability in weights.items()},
            len(indices),
        )
        assigned_statuses: list[str] = []
        for status, count in counts.items():
            assigned_statuses.extend([status] * count)
        shuffled = np.array(assigned_statuses, dtype=object)
        rng.shuffle(shuffled)
        rebalanced.loc[indices, "MissionStatus"] = shuffled.tolist()

    rebalanced = rebalanced.drop(columns=["parsed_date", "year"])
    return rebalanced


def _sample_price(rng: np.random.Generator) -> float:
    if rng.random() < 0.15:
        return np.nan
    return _sample_price_value(rng)


def _sample_price_value(rng: np.random.Generator) -> float:
    raw_price = rng.lognormal(mean=np.log(72.0), sigma=0.7)
    return float(np.round(np.clip(raw_price, 10.0, 500.0), 1))


def _rebalance_missing_prices(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rebalanced = df.copy()
    target_missing = int(round(len(rebalanced) * 0.15))
    current_missing = rebalanced.index[rebalanced["Price"].isna()].tolist()

    if len(current_missing) > target_missing:
        keep_missing = set(rng.choice(current_missing, size=target_missing, replace=False).tolist())
        fill_indices = [index for index in current_missing if index not in keep_missing]
        for index in fill_indices:
            rebalanced.at[index, "Price"] = _sample_price_value(rng)
    elif len(current_missing) < target_missing:
        candidates = rebalanced.index[~rebalanced["Price"].isna()].tolist()
        add_missing = rng.choice(candidates, size=target_missing - len(current_missing), replace=False).tolist()
        rebalanced.loc[add_missing, "Price"] = np.nan

    return rebalanced


def _sample_time(rng: np.random.Generator) -> str:
    hour = int(rng.integers(0, 24))
    minute = int(rng.choice(np.arange(0, 60, 5)))
    return f"{hour:02d}:{minute:02d}"


def _sample_location(profile: CompanyProfile, year: int, rng: np.random.Generator) -> str:
    if profile.name == "CASC" and year < 2016:
        eligible = tuple(location for location in profile.locations if "Wenchang" not in location)
        return str(rng.choice(eligible))
    if profile.name == "SpaceX" and year < 2013:
        eligible = tuple(location for location in profile.locations if "Vandenberg" not in location)
        return str(rng.choice(eligible))
    if profile.name == "Roscosmos" and year < 2016:
        eligible = tuple(location for location in profile.locations if "Vostochny" not in location)
        return str(rng.choice(eligible))
    return str(rng.choice(profile.locations))


def _sample_rocket(profile: CompanyProfile, year: int, rng: np.random.Generator) -> str:
    rockets = list(profile.rockets)
    if profile.name == "NASA" and year > 2011:
        rockets = [rocket for rocket in rockets if rocket != "Space Shuttle"]
    if profile.name == "SpaceX":
        if year < 2010:
            rockets = ["Falcon 1", "Falcon 9"]
        elif year < 2018:
            rockets = ["Falcon 9"]
    if profile.name == "RVSN USSR" and year < 1961:
        rockets = [rocket for rocket in rockets if rocket not in {"Energia", "Soyuz-2.1a", "Soyuz-FG", "Proton-M"}]
    if profile.name == "Roscosmos" and year < 2000:
        rockets = [rocket for rocket in rockets if rocket != "Angara A5"]
    return str(rng.choice(rockets))


def _sample_rocket_status(year: int, rocket: str, rng: np.random.Generator) -> str:
    if year < 2001:
        return "Retired"
    if rng.random() < 0.88:
        return "Active"
    return "Retired"


def _mission_number(company: str, prefix: str, counters: dict[str, int]) -> int:
    key = f"{company}:{prefix}"
    counters[key] = counters.get(key, 0) + 1
    return counters[key]


def _compose_mission_name(
    profile: CompanyProfile,
    rocket: str,
    year: int,
    rng: np.random.Generator,
    counters: dict[str, int],
) -> str:
    prefix = str(rng.choice(profile.mission_prefixes))
    number = _mission_number(profile.name, prefix, counters)

    if profile.name == "NASA":
        if prefix in {"Mercury", "Gemini", "Apollo"}:
            return f"{prefix} {number}"
        if prefix == "STS":
            return f"STS-{number:02d}"
        return f"{prefix} Mission {number}"
    if profile.name == "RVSN USSR":
        if prefix in {"Sputnik", "Luna", "Vostok", "Voskhod", "Soyuz", "Salyut"}:
            return f"{prefix} {number}"
        return f"{prefix}-{1957 + number}"
    if profile.name == "CASC":
        if prefix in {"Shenzhou", "Chang'e", "Tianzhou"}:
            return f"{prefix} {number}"
        if prefix == "Long March Test":
            return f"Long March {rocket.split()[-1]} Demo {number}"
        return f"{prefix} {year % 100}{number:02d}"
    if profile.name == "Arianespace":
        if prefix == "Ariane Flight":
            return f"VA{number:03d}"
        return f"{prefix} {number}"
    if profile.name == "SpaceX":
        if prefix == "Starlink":
            return f"Starlink Group {1 + (number - 1) // 5}-{((number - 1) % 60) + 1}"
        if prefix == "Crew Dragon":
            label = "Demo" if number <= 2 else "Crew"
            return f"Crew Dragon {label} {number}"
        return f"{prefix} {number}"
    if profile.name == "ISRO":
        if prefix in {"PSLV-C", "GSLV-F"}:
            return f"{prefix}{number:02d}"
        if prefix == "Mars Orbiter" and number == 1:
            return "Mars Orbiter Mission"
        return f"{prefix} {number}"
    if profile.name == "JAXA":
        if prefix == "H-IIA F":
            return f"H-IIA Flight {number}"
        if prefix == "Epsilon Flight":
            return f"Epsilon Flight {number}"
        return f"{prefix} {number}"
    if profile.name == "Roscosmos":
        if prefix in {"Soyuz MS", "Progress M"}:
            return f"{prefix}-{number:02d}"
        return f"{prefix} {number}"
    if profile.name == "ESA":
        return f"{prefix} {number}"
    if prefix == "Rocket Lab":
        return f"Electron Flight {number}"
    return f"{prefix} {number}"


def _generate_synthetic_dataframe(total_rows: int = DEFAULT_ROWS, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    company_counts = _allocate_company_counts(total_rows)
    mission_counters: dict[str, int] = {}
    rows: list[dict[str, object]] = []

    for profile in COMPANY_PROFILES:
        for _ in range(company_counts[profile.name]):
            year = _sample_year(profile, rng)
            month = int(rng.integers(1, 13))
            day = int(rng.integers(1, 29))
            launch_date = pd.Timestamp(year=year, month=month, day=day)
            rocket = _sample_rocket(profile, year, rng)
            location = _sample_location(profile, year, rng)
            rows.append(
                {
                    "Company": profile.name,
                    "Location": location,
                    "Date": launch_date.strftime("%Y-%m-%d"),
                    "Time": _sample_time(rng),
                    "Rocket": rocket,
                    "Mission": _compose_mission_name(profile, rocket, year, rng, mission_counters),
                    "RocketStatus": _sample_rocket_status(year, rocket, rng),
                    "Price": _sample_price(rng),
                    "MissionStatus": _sample_status(year, rng),
                }
            )

    raw_df = pd.DataFrame(rows).sort_values(["Date", "Time", "Company"]).reset_index(drop=True)
    raw_df = _rebalance_missing_prices(raw_df, rng)
    raw_df = _rebalance_mission_statuses(raw_df, rng)
    enriched = enrich_dataframe(raw_df)
    enriched["Date"] = enriched["Date"].dt.strftime("%Y-%m-%d")
    return enriched


def create_sample_dataset(path: Path | str = SAMPLE_RAW_PATH, rows: int = DEFAULT_ROWS) -> Path:
    path = Path(path)
    sample_df = _generate_synthetic_dataframe(total_rows=rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(path, index=False)
    LOGGER.info("Generated rich synthetic dataset with %s rows at %s", len(sample_df), path)
    return path


def resolve_input_path(csv_path: Path | str, use_sample: bool = False) -> Path:
    csv_path = Path(csv_path).expanduser().resolve()
    if use_sample:
        LOGGER.info("`--use-sample` enabled. Generating synthetic mission data.")
        return create_sample_dataset()

    if csv_path.exists():
        return csv_path

    LOGGER.warning(
        "Dataset not found at %s. Generating a synthetic mission dataset instead.",
        csv_path,
    )
    return create_sample_dataset()


def enrich_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    validate_schema(df.columns)
    enriched = df.copy()
    enriched["Date"] = pd.to_datetime(enriched["Date"], errors="coerce", format="mixed")
    invalid_dates = int(enriched["Date"].isna().sum())
    if invalid_dates:
        raise ValueError(f"Unable to parse {invalid_dates} rows in the Date column.")

    enriched["country"] = enriched["Location"].apply(classify_country)
    enriched["year"] = enriched["Date"].dt.year.astype("int64")
    enriched["month"] = enriched["Date"].dt.month.astype("int64")
    enriched["decade"] = (enriched["year"] // 10 * 10).astype(str) + "s"
    enriched["is_space_race"] = enriched["year"].between(1957, 1975, inclusive="both")
    return enriched


def _normalize_mission_status(value: object) -> str:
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


def _normalize_price(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    cleaned = (
        series.astype(str)
        .str.replace(r"[^0-9.]+", "", regex=True)
        .replace({"": pd.NA, "nan": pd.NA})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def build_clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates(subset=["Rocket", "Date", "Mission"]).reset_index(drop=True)
    cleaned["MissionStatus"] = cleaned["MissionStatus"].apply(_normalize_mission_status)
    cleaned["Price"] = _normalize_price(cleaned["Price"])

    company_medians = cleaned.groupby("Company")["Price"].transform("median")
    overall_median = cleaned["Price"].median()
    cleaned["Price"] = cleaned["Price"].fillna(company_medians).fillna(overall_median)
    cleaned["country"] = cleaned["Location"].apply(classify_country)
    cleaned["year"] = cleaned["Date"].dt.year.astype("int64")
    cleaned["month"] = cleaned["Date"].dt.month.astype("int64")
    cleaned["decade"] = (cleaned["year"] // 10 * 10).astype(str) + "s"
    cleaned["is_space_race"] = cleaned["year"].between(1957, 1975, inclusive="both")
    return cleaned


def ingest_csv(
    csv_path: Path | str = DEFAULT_RAW_PATH,
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    use_sample: bool = False,
) -> pd.DataFrame:
    configure_logging()
    csv_path = resolve_input_path(csv_path, use_sample=use_sample)
    output_path = Path(output_path).expanduser().resolve()
    LOGGER.info("Starting ingestion from %s", csv_path)

    df = pd.read_csv(csv_path)
    processed = enrich_dataframe(df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed.to_parquet(output_path, index=False)

    cleaned = build_clean_dataset(processed)
    DEFAULT_CLEAN_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(DEFAULT_CLEAN_OUTPUT_PATH, index=False)

    LOGGER.info("Saved %s processed rows to %s", len(processed), output_path)
    LOGGER.info("Saved %s cleaned rows to %s", len(cleaned), DEFAULT_CLEAN_OUTPUT_PATH)
    return processed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest the Space Race missions CSV.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_RAW_PATH,
        help="Path to the raw space_missions.csv file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to the output parquet file.",
    )
    parser.add_argument(
        "--use-sample",
        action="store_true",
        help="Generate and ingest the rich synthetic dataset instead of reading an external CSV.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    df = ingest_csv(args.input, args.output, use_sample=args.use_sample)
    print(f"Ingested {len(df):,} rows to {args.output}")


if __name__ == "__main__":
    main()
