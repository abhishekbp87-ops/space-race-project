from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

try:
    from src.analysis import (
        cumulative_launches,
        launches_by_year,
        mission_outcome_breakdown,
        success_rate_by_country_decade,
        top_rockets_by_launches,
    )
except ImportError:
    from analysis import (
        cumulative_launches,
        launches_by_year,
        mission_outcome_breakdown,
        success_rate_by_country_decade,
        top_rockets_by_launches,
    )

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "missions_clean.parquet"
DEFAULT_MILESTONES_PATH = PROJECT_ROOT / "data" / "raw" / "milestones.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "figures"

COUNTRY_COLORS = {
    "USA": "#639922",
    "USSR/Russia": "#378ADD",
    "India": "#FF9933",
    "China": "#D94F4F",
    "Japan": "#F6C85F",
    "Europe": "#7F7EFF",
    "Other": "#9CA3AF",
}
STATUS_COLORS = {
    "Success": "#50C878",
    "Partial Failure": "#F6C85F",
    "Failure": "#D94F4F",
    "Prelaunch Failure": "#B26FFF",
}

plt.style.use("dark_background")
sns.set_theme(style="darkgrid")


def _finalize_plot(ax: plt.Axes, save_path: Path | str | None) -> plt.Axes:
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        ax.figure.savefig(save_path, dpi=150, bbox_inches="tight")
    return ax


def plot_launches_by_year(
    df: pd.DataFrame,
    ax: plt.Axes | None = None,
    save_path: Path | str | None = None,
) -> plt.Axes:
    """Stacked bar chart of launches per year by country."""
    data = launches_by_year(df)
    ax = ax or plt.subplots(figsize=(14, 6))[1]
    if data.empty:
        ax.set_title("Launches by Year")
        ax.text(0.5, 0.5, "No data available", ha="center", va="center")
        return _finalize_plot(ax, save_path)

    pivoted = (
        data.pivot(index="year", columns="country", values="launch_count")
        .fillna(0)
        .sort_index()
    )
    colors = [COUNTRY_COLORS.get(country, COUNTRY_COLORS["Other"]) for country in pivoted.columns]
    pivoted.plot(kind="bar", stacked=True, ax=ax, color=colors, width=0.9)
    ax.set_title("Launches by Year by Country")
    ax.set_xlabel("Year")
    ax.set_ylabel("Launches")
    ax.legend(title="Country", bbox_to_anchor=(1.02, 1), loc="upper left")
    return _finalize_plot(ax, save_path)


def plot_cumulative_launches(
    df: pd.DataFrame,
    ax: plt.Axes | None = None,
    save_path: Path | str | None = None,
) -> plt.Axes:
    """Line chart of cumulative launches by country."""
    data = cumulative_launches(df)
    ax = ax or plt.subplots(figsize=(14, 6))[1]
    if data.empty:
        ax.set_title("Cumulative Launches")
        ax.text(0.5, 0.5, "No data available", ha="center", va="center")
        return _finalize_plot(ax, save_path)

    sns.lineplot(
        data=data,
        x="year",
        y="cumulative_launches",
        hue="country",
        palette=COUNTRY_COLORS,
        linewidth=2.2,
        ax=ax,
    )
    ax.set_title("Cumulative Launches Race")
    ax.set_xlabel("Year")
    ax.set_ylabel("Cumulative Launches")
    ax.legend(title="Country", bbox_to_anchor=(1.02, 1), loc="upper left")
    return _finalize_plot(ax, save_path)


def plot_top_rockets(
    df: pd.DataFrame,
    ax: plt.Axes | None = None,
    save_path: Path | str | None = None,
    n: int = 10,
) -> plt.Axes:
    """Horizontal bar chart of top rockets by launch count."""
    data = top_rockets_by_launches(df, n=n)
    ax = ax or plt.subplots(figsize=(10, 6))[1]
    if data.empty:
        ax.set_title("Top Rockets")
        ax.text(0.5, 0.5, "No data available", ha="center", va="center")
        return _finalize_plot(ax, save_path)

    sns.barplot(data=data, x="launch_count", y="Rocket", color="#378ADD", ax=ax)
    ax.set_title(f"Top {n} Rockets by Launch Count")
    ax.set_xlabel("Launch Count")
    ax.set_ylabel("Rocket")
    return _finalize_plot(ax, save_path)


def plot_success_rate_heatmap(
    df: pd.DataFrame,
    ax: plt.Axes | None = None,
    save_path: Path | str | None = None,
) -> plt.Axes:
    """Heatmap of success rates by country and decade."""
    data = success_rate_by_country_decade(df)
    ax = ax or plt.subplots(figsize=(10, 6))[1]
    if data.empty:
        ax.set_title("Success Rate Heatmap")
        ax.text(0.5, 0.5, "No data available", ha="center", va="center")
        return _finalize_plot(ax, save_path)

    pivoted = data.pivot(index="country", columns="decade", values="success_rate").fillna(0)
    sns.heatmap(pivoted, annot=True, fmt=".1f", cmap="viridis", ax=ax, cbar_kws={"label": "%"})
    ax.set_title("Success Rate by Country and Decade")
    ax.set_xlabel("Decade")
    ax.set_ylabel("Country")
    return _finalize_plot(ax, save_path)


def plot_mission_outcomes_donut(
    df: pd.DataFrame,
    country: str,
    ax: plt.Axes | None = None,
    save_path: Path | str | None = None,
) -> plt.Axes:
    """Donut chart for mission outcomes in a given country."""
    data = mission_outcome_breakdown(df, country=country)
    ax = ax or plt.subplots(figsize=(6, 6))[1]
    if data.empty:
        ax.set_title(f"{country} Mission Outcomes")
        ax.text(0.5, 0.5, "No data available", ha="center", va="center")
        return _finalize_plot(ax, save_path)

    colors = [STATUS_COLORS.get(status, "#9CA3AF") for status in data["MissionStatus"]]
    ax.pie(
        data["count"],
        labels=data["MissionStatus"],
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops={"width": 0.45, "edgecolor": "#111827"},
    )
    ax.set_title(f"{country} Mission Outcomes")
    return _finalize_plot(ax, save_path)


def load_milestones(path: Path | str = DEFAULT_MILESTONES_PATH) -> pd.DataFrame:
    """Load curated milestones data from JSON."""
    with Path(path).open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    milestones = pd.DataFrame(records)
    milestones["date"] = pd.to_datetime(milestones["date"], errors="coerce")
    return milestones.sort_values("date").reset_index(drop=True)


def plot_milestones_timeline(
    df: pd.DataFrame,
    ax: plt.Axes | None = None,
    save_path: Path | str | None = None,
) -> plt.Axes:
    """Timeline plot for curated milestones."""
    ax = ax or plt.subplots(figsize=(14, 5))[1]
    if df.empty:
        ax.set_title("Space Race Timeline")
        ax.text(0.5, 0.5, "No milestones available", ha="center", va="center")
        return _finalize_plot(ax, save_path)

    baseline = [0] * len(df)
    colors = [COUNTRY_COLORS.get(country, COUNTRY_COLORS["Other"]) for country in df["country"]]
    ax.scatter(df["date"], baseline, s=100, c=colors, zorder=3)
    for _, row in df.iterrows():
        ax.vlines(row["date"], 0, 0.25, color=COUNTRY_COLORS.get(row["country"], "#9CA3AF"), alpha=0.6)
        ax.text(
            row["date"],
            0.3,
            row["event"],
            rotation=45,
            ha="left",
            va="bottom",
            fontsize=9,
        )

    ax.set_title("Space Milestones Timeline")
    ax.set_xlabel("Date")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    return _finalize_plot(ax, save_path)


def generate_all_figures(
    data_path: Path | str = DEFAULT_DATA_PATH,
    milestones_path: Path | str = DEFAULT_MILESTONES_PATH,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
) -> None:
    output_dir = Path(output_dir)
    df = pd.read_parquet(data_path)
    milestones = load_milestones(milestones_path)

    plot_launches_by_year(df, save_path=output_dir / "launches_by_year.png")
    plot_cumulative_launches(df, save_path=output_dir / "cumulative_launches.png")
    plot_top_rockets(df, save_path=output_dir / "top_rockets.png")
    plot_success_rate_heatmap(df, save_path=output_dir / "success_rate_heatmap.png")
    for country in ("USA", "USSR/Russia", "India"):
        plot_mission_outcomes_donut(
            df,
            country=country,
            save_path=output_dir / f"mission_outcomes_{country.replace('/', '_')}.png",
        )
    plot_milestones_timeline(milestones, save_path=output_dir / "milestones_timeline.png")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate Space Race visualizations.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the cleaned missions dataset.",
    )
    parser.add_argument(
        "--milestones",
        type=Path,
        default=DEFAULT_MILESTONES_PATH,
        help="Path to the curated milestones JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for exported figure files.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    generate_all_figures(args.input, args.milestones, args.output_dir)
    print(f"Saved figures to {args.output_dir}")


if __name__ == "__main__":
    main()

