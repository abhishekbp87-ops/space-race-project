from __future__ import annotations

import io
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from dash import Dash, Input, Output, State, callback, ctx, dash_table, dcc, html, no_update
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.clean import clean_file
    from src.ingest import DEFAULT_OUTPUT_PATH, DEFAULT_RAW_PATH, ingest_csv
except ImportError:
    from clean import clean_file
    from ingest import DEFAULT_OUTPUT_PATH, DEFAULT_RAW_PATH, ingest_csv

BG_PRIMARY = "#0a0e1a"
BG_SECONDARY = "#111827"
BG_CARD = "#1a2235"
BG_SIDEBAR = "#0d1321"
ACCENT_BLUE = "#4f8ef7"
ACCENT_GREEN = "#22c55e"
ACCENT_AMBER = "#f59e0b"
ACCENT_PURPLE = "#a78bfa"
ACCENT_PINK = "#f472b6"
TEXT_PRIMARY = "#f1f5f9"
TEXT_MUTED = "#64748b"
BORDER = "#1e293b"
GRID_COLOR = "rgba(255,255,255,0.05)"

COUNTRY_COLORS = {
    "USSR/Russia": ACCENT_BLUE,
    "USA": ACCENT_GREEN,
    "India": ACCENT_AMBER,
    "China": ACCENT_PURPLE,
    "Europe": ACCENT_PINK,
    "Japan": "#06b6d4",
    "International": "#94a3b8",
}

EXTRA_COUNTRY_COLORS = {
    "Brazil": "#fb7185",
    "Other": "#475569",
    "Others": "#475569",
}
ALL_COUNTRY_COLORS = {**COUNTRY_COLORS, **EXTRA_COUNTRY_COLORS}

STATUS_COLORS = {
    "Success": ACCENT_GREEN,
    "Partial Failure": ACCENT_AMBER,
    "Failure": "#ef4444",
    "Prelaunch Failure": "#7f1d1d",
}

GRAPH_CONFIG = {
    "displayModeBar": True,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "missions_clean.parquet"
FALLBACK_DATA_PATH = DEFAULT_OUTPUT_PATH
LOGGER = logging.getLogger(__name__)

TIMELINE_MILESTONES = [
    {
        "date": "1957-10-04",
        "country": "USSR/Russia",
        "title": "Sputnik 1",
        "description": "First satellite",
        "filter_group": "ussr",
    },
    {
        "date": "1957-11-03",
        "country": "USSR/Russia",
        "title": "Sputnik 2 / Laika",
        "description": "First living creature in orbit",
        "filter_group": "ussr",
    },
    {
        "date": "1958-01-31",
        "country": "USA",
        "title": "Explorer 1",
        "description": "First US satellite",
        "filter_group": "usa",
    },
    {
        "date": "1961-04-12",
        "country": "USSR/Russia",
        "title": "Vostok 1 / Gagarin",
        "description": "First human in space",
        "filter_group": "ussr",
    },
    {
        "date": "1961-05-05",
        "country": "USA",
        "title": "Freedom 7 / Shepard",
        "description": "First American in space",
        "filter_group": "usa",
    },
    {
        "date": "1963-06-16",
        "country": "USSR/Russia",
        "title": "Vostok 6 / Tereshkova",
        "description": "First woman in space",
        "filter_group": "ussr",
    },
    {
        "date": "1965-03-18",
        "country": "USSR/Russia",
        "title": "Voskhod 2 / Leonov",
        "description": "First spacewalk",
        "filter_group": "ussr",
    },
    {
        "date": "1966-02-03",
        "country": "USSR/Russia",
        "title": "Luna 9",
        "description": "First soft Moon landing",
        "filter_group": "ussr",
    },
    {
        "date": "1969-07-20",
        "country": "USA",
        "title": "Apollo 11",
        "description": "First humans on Moon",
        "filter_group": "usa",
    },
    {
        "date": "1971-04-19",
        "country": "USSR/Russia",
        "title": "Salyut 1",
        "description": "First space station",
        "filter_group": "ussr",
    },
    {
        "date": "1981-04-12",
        "country": "USA",
        "title": "STS-1 Columbia",
        "description": "First Space Shuttle",
        "filter_group": "usa",
    },
    {
        "date": "1998-11-20",
        "country": "International",
        "title": "Zarya",
        "description": "ISS assembly begins",
        "filter_group": "modern",
    },
    {
        "date": "2015-12-21",
        "country": "USA",
        "title": "Falcon 9",
        "description": "First rocket landing",
        "filter_group": "modern",
    },
    {
        "date": "2020-05-30",
        "country": "USA",
        "title": "Crew Dragon",
        "description": "First commercial crewed flight",
        "filter_group": "modern",
    },
]

SITE_COORDS = {
    "Baikonur Cosmodrome, Kazakhstan": (45.9203, 63.3422),
    "Plesetsk Cosmodrome, Russia": (62.9256, 40.5778),
    "Kapustin Yar, Russia": (48.5750, 45.7500),
    "Cape Canaveral, Florida, USA": (28.3922, -80.6077),
    "Kennedy Space Center, Florida, USA": (28.5729, -80.6490),
    "Vandenberg, California, USA": (34.7420, -120.5724),
    "Wallops Flight Facility, Virginia, USA": (37.9402, -75.4664),
    "Jiuquan Satellite Launch Center, China": (40.9606, 100.2983),
    "Xichang Satellite Launch Center, China": (28.2460, 102.0266),
    "Taiyuan Satellite Launch Center, China": (38.8491, 111.6085),
    "Wenchang Spacecraft Launch Site, China": (19.6144, 110.9511),
    "Guiana Space Centre, Kourou, France": (5.2390, -52.7680),
    "Satish Dhawan Space Centre, Sriharikota, India": (13.7330, 80.2350),
    "Tanegashima Space Center, Japan": (30.4010, 130.9760),
    "Uchinoura Space Center, Japan": (31.2519, 131.0789),
    "Vostochny Cosmodrome, Russia": (51.8844, 128.3339),
    "Sea Launch Odyssey, Sea Launch": (0.0000, -154.0000),
    "Alcantara Launch Center, Brazil": (-2.3731, -44.3964),
    "Launch Complex 1, Mahia, New Zealand": (-39.2617, 177.8649),
}

COUNTRY_ORDER = ["USSR/Russia", "USA", "China", "Europe", "India", "Japan", "International", "Brazil", "Other"]
DECADE_WINDOWS = {
    "all": None,
    "cold_war": (1957, 1991),
    "post_cold_war": (1992, 2000),
    "modern": (2001, 2020),
}


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def register_template() -> None:
    template = go.layout.Template()
    template.layout.paper_bgcolor = BG_PRIMARY
    template.layout.plot_bgcolor = BG_SECONDARY
    template.layout.font.color = TEXT_PRIMARY
    template.layout.font.family = "Inter, system-ui, sans-serif"
    template.layout.xaxis.gridcolor = GRID_COLOR
    template.layout.yaxis.gridcolor = GRID_COLOR
    template.layout.xaxis.linecolor = BORDER
    template.layout.yaxis.linecolor = BORDER
    template.layout.hoverlabel.bgcolor = BG_CARD
    template.layout.hoverlabel.bordercolor = BORDER
    template.layout.hoverlabel.font.color = TEXT_PRIMARY
    template.layout.margin = dict(l=50, r=30, t=60, b=50)
    pio.templates["space_dark"] = template
    pio.templates.default = "space_dark"


def ensure_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        LOGGER.warning("Clean dataset missing. Rebuilding the pipeline.")
        ingest_csv(DEFAULT_RAW_PATH, FALLBACK_DATA_PATH, use_sample=not DEFAULT_RAW_PATH.exists())
        clean_file(FALLBACK_DATA_PATH, DATA_PATH, auto_ingest=False)

    if DATA_PATH.exists():
        return pd.read_parquet(DATA_PATH)
    if FALLBACK_DATA_PATH.exists():
        return pd.read_parquet(FALLBACK_DATA_PATH)
    return pd.DataFrame()


def serialize_df(df: pd.DataFrame) -> str:
    return df.to_json(date_format="iso", orient="split")


def deserialize_df(payload: str | None) -> pd.DataFrame:
    if not payload:
        return pd.DataFrame()
    frame = pd.read_json(io.StringIO(payload), orient="split")
    if "Date" in frame.columns:
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    return frame


def prepare_filtered_frame(filtered: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    prepared = filtered.copy()
    print(prepared.columns.tolist())
    prepared.columns = prepared.columns.str.strip()
    prepared.columns = prepared.columns.str.lower()

    if "country" not in prepared.columns:
        prepared = prepared.reset_index()
        print(prepared.columns.tolist())

    canonical_columns = {
        "company": "Company",
        "location": "Location",
        "date": "Date",
        "time": "Time",
        "rocket": "Rocket",
        "mission": "Mission",
        "rocketstatus": "RocketStatus",
        "price": "Price",
        "missionstatus": "MissionStatus",
        "country": "country",
        "year": "year",
        "month": "month",
        "decade": "decade",
        "is_space_race": "is_space_race",
    }
    prepared = prepared.rename(
        columns={column: canonical_columns[column] for column in prepared.columns if column in canonical_columns}
    )

    country_column = "country" if "country" in prepared.columns else None
    return prepared, country_column


def make_country_options(countries: list[str]) -> list[dict[str, object]]:
    options: list[dict[str, object]] = []
    for country in countries:
        color = ALL_COUNTRY_COLORS.get(country, "#94a3b8")
        label = html.Span(
            [
                html.Span(className="country-dot", style={"backgroundColor": color}),
                html.Span(country),
            ],
            className="country-label",
        )
        options.append({"label": label, "value": country})
    return options


def parse_decade_filter(value: str | None) -> tuple[int, int] | None:
    if not value:
        return None
    return DECADE_WINDOWS.get(value)


def apply_sidebar_filters(
    df: pd.DataFrame,
    year_range: list[int] | tuple[int, int] | None,
    countries: list[str] | None,
    mission_statuses: list[str] | None,
    decade: str | None,
) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    filtered = df.copy()
    if year_range:
        filtered = filtered[filtered["year"].between(int(year_range[0]), int(year_range[1]))]
    if countries:
        filtered = filtered[filtered["country"].isin(countries)]
    if mission_statuses:
        filtered = filtered[filtered["MissionStatus"].isin(mission_statuses)]
    decade_window = parse_decade_filter(decade)
    if decade_window:
        filtered = filtered[filtered["year"].between(decade_window[0], decade_window[1])]
    return filtered.sort_values(["Date", "Mission"]).reset_index(drop=True)


def empty_figure(title: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template="space_dark",
        title=title,
        annotations=[
            {
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
                "text": "No data available for the selected filters",
                "showarrow": False,
                "font": {"size": 16, "color": TEXT_MUTED},
            }
        ],
    )
    return fig


def apply_chart_layout(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        template="space_dark",
        title={"text": title, "font": {"size": 16, "color": TEXT_PRIMARY}},
        showlegend=True,
        legend={
            "yanchor": "top",
            "y": 0.99,
            "xanchor": "right",
            "x": 0.99,
            "bgcolor": "rgba(17,24,39,0.55)",
            "bordercolor": BORDER,
            "borderwidth": 1,
        },
    )
    return fig


def format_money(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"${float(value):,.1f}M"


def success_color(rate: float) -> str:
    if rate > 85:
        return ACCENT_GREEN
    if rate >= 70:
        return ACCENT_AMBER
    return "#ef4444"


def loading_graph(graph_id: str, graph_class: str = "graph-card") -> dcc.Loading:
    return dcc.Loading(
        type="cube",
        color=ACCENT_BLUE,
        children=dcc.Graph(id=graph_id, className=graph_class, config=GRAPH_CONFIG),
    )


def metric_card(title: str, value: str, subtitle: str, accent: str) -> html.Div:
    return html.Div(
        [
            html.Div(title, className="metric-title"),
            html.Div(value, className="metric-value", style={"color": accent}),
            html.Div(subtitle, className="metric-subtitle"),
        ],
        className="metric-card",
        style={"borderTop": f"3px solid {accent}"},
    )


def stat_card(title: str, value: str, subtitle: str, accent: str) -> html.Div:
    return html.Div(
        [
            html.Div(title, className="metric-title"),
            html.Div(value, className="metric-value", style={"color": accent}),
            html.Div(subtitle, className="metric-subtitle"),
        ],
        className="metric-card compact-card",
        style={"borderTop": f"3px solid {accent}"},
    )


def build_overview_launches_chart(filtered: pd.DataFrame) -> go.Figure:
    if filtered.empty:
        return empty_figure("Launches Per Year")

    chart_df = filtered.copy()
    chart_df["group"] = np.where(
        chart_df["country"].eq("USSR/Russia"),
        "USSR/Russia",
        np.where(chart_df["country"].eq("USA"), "USA", "Others"),
    )
    yearly = (
        chart_df.groupby(["year", "group"])
        .size()
        .reset_index(name="launch_count")
        .sort_values(["year", "group"])
    )
    all_years = np.arange(int(chart_df["year"].min()), int(chart_df["year"].max()) + 1)
    pivot = yearly.pivot(index="year", columns="group", values="launch_count").reindex(all_years, fill_value=0)

    fig = go.Figure()
    group_order = ["USSR/Russia", "USA", "Others"]
    group_colors = {"USSR/Russia": ACCENT_BLUE, "USA": ACCENT_GREEN, "Others": "#94a3b8"}
    for group in group_order:
        fig.add_bar(
            x=pivot.index,
            y=pivot.get(group, pd.Series(0, index=pivot.index)),
            name=group,
            marker_color=group_colors[group],
            hovertemplate="Year %{x}<br>Country %{fullData.name}<br>Launches %{y}<extra></extra>",
        )

    totals = pivot.sum(axis=1).rolling(window=5, min_periods=1).mean()
    fig.add_trace(
        go.Scatter(
            x=totals.index,
            y=totals.values,
            name="5-Year Trend",
            mode="lines",
            line={"color": "#e2e8f0", "dash": "dash", "width": 2},
            hovertemplate="Year %{x}<br>Trend %{y:.1f}<extra></extra>",
        )
    )

    key_events = {
        1957: "Sputnik",
        1961: "Gagarin",
        1969: "Moon Landing",
        1986: "Challenger",
        1998: "ISS begins",
        2015: "Falcon 9 lands",
    }
    year_min = int(chart_df["year"].min())
    year_max = int(chart_df["year"].max())
    for year, label in key_events.items():
        if year_min <= year <= year_max:
            fig.add_vline(
                x=year,
                line_width=1,
                line_dash="dot",
                line_color="rgba(255,255,255,0.25)",
                annotation_text=label,
                annotation_position="top",
                annotation_font_color=TEXT_MUTED,
            )

    fig.update_layout(barmode="group")
    fig.update_xaxes(title="Year")
    fig.update_yaxes(title="Launches")
    return apply_chart_layout(fig, "Launches Per Year")


def build_world_map(filtered: pd.DataFrame) -> go.Figure:
    if filtered.empty:
        return empty_figure("Launch Sites World Map")

    sites = (
        filtered.groupby(["Location", "country"])
        .size()
        .reset_index(name="launch_count")
        .sort_values("launch_count", ascending=False)
    )
    sites["lat"] = sites["Location"].map(lambda value: SITE_COORDS.get(value, (0.0, 0.0))[0])
    sites["lon"] = sites["Location"].map(lambda value: SITE_COORDS.get(value, (0.0, 0.0))[1])

    fig = px.scatter_geo(
        sites,
        lat="lat",
        lon="lon",
        size="launch_count",
        color="country",
        hover_name="Location",
        hover_data={"launch_count": True, "lat": False, "lon": False},
        color_discrete_map=ALL_COUNTRY_COLORS,
        projection="natural earth",
    )
    fig.update_traces(marker={"opacity": 0.85, "line": {"width": 1, "color": BG_PRIMARY}})
    fig.update_geos(
        bgcolor=BG_SECONDARY,
        showland=True,
        landcolor="#172033",
        showocean=True,
        oceancolor="#09111f",
        showcountries=True,
        countrycolor=BORDER,
        showcoastlines=True,
        coastlinecolor=BORDER,
        lakecolor="#09111f",
    )
    return apply_chart_layout(fig, "Launch Sites World Map")


def build_cumulative_chart(filtered: pd.DataFrame) -> go.Figure:
    if filtered.empty:
        return empty_figure("Cumulative Race Chart")

    grouped = (
        filtered.groupby(["year", "country"])
        .size()
        .reset_index(name="launch_count")
        .sort_values(["country", "year"])
    )
    grouped["cumulative_launches"] = grouped.groupby("country")["launch_count"].cumsum()
    fig = px.area(
        grouped,
        x="year",
        y="cumulative_launches",
        color="country",
        color_discrete_map=ALL_COUNTRY_COLORS,
        line_group="country",
    )
    fig.update_traces(opacity=0.3, line={"width": 2})

    ussr_line = grouped[grouped["country"] == "USSR/Russia"]
    usa_line = grouped[grouped["country"] == "USA"]
    if not ussr_line.empty:
        point = ussr_line.iloc[min(5, len(ussr_line) - 1)]
        fig.add_annotation(
            x=point["year"],
            y=point["cumulative_launches"],
            text="USSR surges ahead",
            showarrow=True,
            arrowcolor=ACCENT_BLUE,
            font={"color": TEXT_MUTED},
        )
    if not usa_line.empty:
        point = usa_line.iloc[min(8, len(usa_line) - 1)]
        fig.add_annotation(
            x=point["year"],
            y=point["cumulative_launches"],
            text="USA accelerates in the 1960s",
            showarrow=True,
            arrowcolor=ACCENT_GREEN,
            font={"color": TEXT_MUTED},
        )

    fig.update_xaxes(title="Year")
    fig.update_yaxes(title="Cumulative Launches")
    return apply_chart_layout(fig, "Cumulative Race Chart")


def build_kpi_cards(filtered: pd.DataFrame) -> list[html.Div]:
    if filtered.empty:
        return [
            metric_card("Total Launches", "0", "No missions in view", ACCENT_BLUE),
            metric_card("Overall Success Rate", "0.0%", "Awaiting data", "#ef4444"),
            metric_card("Active Countries / Agencies", "0 / 0", "No active programs", "#94a3b8"),
            metric_card("Peak Year", "N/A", "0 launches", ACCENT_PURPLE),
            metric_card("Total Rockets Used", "0", "No rockets in selection", ACCENT_PINK),
        ]

    total_launches = len(filtered)
    success_rate = float(filtered["MissionStatus"].eq("Success").mean() * 100)
    latest_decade_start = int((filtered["year"].max() // 10) * 10)
    prev_decade_start = latest_decade_start - 10
    current_decade_count = int(filtered["year"].between(latest_decade_start, latest_decade_start + 9).sum())
    prev_decade_count = int(filtered["year"].between(prev_decade_start, prev_decade_start + 9).sum())
    delta = current_decade_count - prev_decade_count
    delta_prefix = "▲" if delta >= 0 else "▼"
    peak = filtered["year"].value_counts().sort_index(ascending=True).sort_values(ascending=False).head(1)
    peak_year = int(peak.index[0])
    peak_count = int(peak.iloc[0])
    country_count = int(filtered["country"].nunique())
    agency_count = int(filtered["Company"].nunique())
    rockets_used = int(filtered["Rocket"].nunique())

    return [
        metric_card("Total Launches", f"{total_launches:,}", f"{delta_prefix} {abs(delta):,} vs prev decade", ACCENT_BLUE),
        metric_card("Overall Success Rate", f"{success_rate:.1f}%", "Outcome quality across filtered launches", success_color(success_rate)),
        metric_card("Active Countries / Agencies", f"{country_count} / {agency_count}", "Countries and agencies in the current slice", ACCENT_PURPLE),
        metric_card("Peak Year", str(peak_year), f"{peak_count} launches", ACCENT_GREEN),
        metric_card("Total Rockets Used", f"{rockets_used:,}", "Unique rocket families in use", ACCENT_PINK),
    ]


def build_country_cards(country_df: pd.DataFrame, country: str) -> list[html.Div]:
    if country_df.empty:
        return [
            stat_card("Total Launches", "0", f"No {country} missions", ALL_COUNTRY_COLORS.get(country, ACCENT_BLUE)),
            stat_card("Success Rate", "0.0%", "No outcome data", "#ef4444"),
            stat_card("Most Used Rocket", "N/A", "No rockets found", ACCENT_PURPLE),
            stat_card("Active Years", "0", "No active span", ACCENT_PINK),
        ]

    total_launches = len(country_df)
    success_rate = float(country_df["MissionStatus"].eq("Success").mean() * 100)
    top_rocket = str(country_df["Rocket"].value_counts().idxmax())
    active_years = int(country_df["year"].nunique())
    years_label = f"{int(country_df['year'].min())} - {int(country_df['year'].max())}"
    accent = ALL_COUNTRY_COLORS.get(country, ACCENT_BLUE)

    return [
        stat_card("Total Launches", f"{total_launches:,}", f"{country} launches in view", accent),
        stat_card("Success Rate", f"{success_rate:.1f}%", "Mission success share", success_color(success_rate)),
        stat_card("Most Used Rocket", top_rocket, "Highest frequency rocket", ACCENT_PURPLE),
        stat_card("Active Years", f"{active_years}", years_label, ACCENT_PINK),
    ]


def build_country_launches_chart(country_df: pd.DataFrame, country: str) -> go.Figure:
    if country_df.empty:
        return empty_figure(f"{country} Launches Per Year")

    yearly = country_df.groupby("year").size().reset_index(name="launch_count")
    fig = go.Figure(
        go.Scatter(
            x=yearly["year"],
            y=yearly["launch_count"],
            mode="lines",
            line={"color": ALL_COUNTRY_COLORS.get(country, ACCENT_BLUE), "width": 3},
            fill="tozeroy",
            fillcolor="rgba(79,142,247,0.22)" if country == "USSR/Russia" else "rgba(34,197,94,0.22)",
            hovertemplate="Year %{x}<br>Launches %{y}<extra></extra>",
            name=country,
        )
    )
    fig.update_xaxes(title="Year")
    fig.update_yaxes(title="Launches")
    return apply_chart_layout(fig, f"{country} Launches Per Year")


def build_country_outcomes_chart(country_df: pd.DataFrame, country: str) -> go.Figure:
    if country_df.empty:
        return empty_figure(f"{country} Mission Outcomes")

    breakdown = (
        country_df.groupby("MissionStatus")
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    breakdown["percentage"] = breakdown["count"] / breakdown["count"].sum() * 100
    success_rate = float(country_df["MissionStatus"].eq("Success").mean() * 100)

    fig = go.Figure(
        go.Pie(
            labels=breakdown["MissionStatus"],
            values=breakdown["count"],
            hole=0.62,
            marker={"colors": [STATUS_COLORS.get(value, "#94a3b8") for value in breakdown["MissionStatus"]]},
            hovertemplate="%{label}<br>%{value} missions<br>%{percent}<extra></extra>",
            textinfo="none",
        )
    )
    fig.add_annotation(
        x=0.5,
        y=0.5,
        showarrow=False,
        text=f"<b>{success_rate:.1f}%</b><br><span style='font-size:12px;color:{TEXT_MUTED}'>Success</span>",
    )
    return apply_chart_layout(fig, f"{country} Mission Outcome Mix")


def build_top_rockets_country_chart(country_df: pd.DataFrame, country: str) -> go.Figure:
    if country_df.empty:
        return empty_figure("Top 10 Rockets by Country")

    rocket_df = (
        country_df.assign(is_success=country_df["MissionStatus"].eq("Success"))
        .groupby("Rocket")
        .agg(launch_count=("Rocket", "size"), success_rate=("is_success", "mean"))
        .reset_index()
        .sort_values(["launch_count", "success_rate"], ascending=[False, False])
        .head(10)
        .sort_values("launch_count", ascending=True)
    )
    rocket_df["success_rate"] = rocket_df["success_rate"] * 100

    fig = px.bar(
        rocket_df,
        x="launch_count",
        y="Rocket",
        orientation="h",
        color="success_rate",
        color_continuous_scale=[[0.0, "#ef4444"], [0.5, ACCENT_AMBER], [1.0, ACCENT_GREEN]],
        hover_data={"success_rate": ":.1f", "launch_count": True},
    )
    fig.update_coloraxes(showscale=False)
    fig.update_traces(
        hovertemplate="Rocket %{y}<br>Launches %{x}<br>Success %{marker.color:.1f}%<extra></extra>"
    )
    fig.update_xaxes(title="Launch Count")
    fig.update_yaxes(title="")
    return apply_chart_layout(fig, f"Top 10 Rockets by {country}")


def build_usa_ussr_donuts(filtered: pd.DataFrame, selected_year: int | None) -> go.Figure:
    if filtered.empty:
        return empty_figure("USSR vs USA Mission Outcomes")

    base = filtered.copy()
    if selected_year is not None:
        base = base[base["year"] == selected_year]
    countries = ["USSR/Russia", "USA"]
    if base.empty:
        return empty_figure("USSR vs USA Mission Outcomes")

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "domain"}, {"type": "domain"}]],
        subplot_titles=countries,
    )
    for index, country in enumerate(countries, start=1):
        country_df = base[base["country"] == country]
        if country_df.empty:
            fig.add_trace(go.Pie(labels=["No Data"], values=[1], hole=0.62, marker={"colors": [BORDER]}), row=1, col=index)
            continue
        breakdown = country_df.groupby("MissionStatus").size().reset_index(name="count")
        fig.add_trace(
            go.Pie(
                labels=breakdown["MissionStatus"],
                values=breakdown["count"],
                hole=0.62,
                marker={"colors": [STATUS_COLORS.get(value, "#94a3b8") for value in breakdown["MissionStatus"]]},
                textinfo="none",
                hovertemplate="%{label}<br>%{value} missions<br>%{percent}<extra></extra>",
                name=country,
            ),
            row=1,
            col=index,
        )
        success_rate = float(country_df["MissionStatus"].eq("Success").mean() * 100)
        fig.add_annotation(
            x=0.22 if index == 1 else 0.78,
            y=0.5,
            text=f"<b>{success_rate:.1f}%</b><br><span style='font-size:12px;color:{TEXT_MUTED}'>Success</span>",
            showarrow=False,
        )

    title = "USSR vs USA Mission Outcomes"
    if selected_year is not None:
        title = f"USSR vs USA Mission Outcomes ({selected_year})"
    return apply_chart_layout(fig, title)


def build_success_rate_trend(filtered: pd.DataFrame, selected_year: int | None) -> go.Figure:
    if filtered.empty:
        return empty_figure("Success Rate Over Time")

    focus = filtered[filtered["country"].isin(["USSR/Russia", "USA", "China", "Europe", "India", "Japan"])]
    if focus.empty:
        return empty_figure("Success Rate Over Time")

    yearly = (
        focus.assign(is_success=focus["MissionStatus"].eq("Success"))
        .groupby(["country", "year"])
        .agg(success_rate=("is_success", "mean"))
        .reset_index()
        .sort_values(["country", "year"])
    )
    yearly["success_rate"] = yearly["success_rate"] * 100
    yearly["smoothed"] = yearly.groupby("country")["success_rate"].transform(
        lambda series: series.rolling(window=3, min_periods=1).mean()
    )
    yearly["rolling_std"] = yearly.groupby("country")["success_rate"].transform(
        lambda series: series.rolling(window=3, min_periods=1).std().fillna(0.0)
    )
    yearly["upper"] = (yearly["smoothed"] + yearly["rolling_std"]).clip(upper=100)
    yearly["lower"] = (yearly["smoothed"] - yearly["rolling_std"]).clip(lower=0)

    fig = go.Figure()
    for country in yearly["country"].drop_duplicates():
        country_df = yearly[yearly["country"] == country]
        color = ALL_COUNTRY_COLORS.get(country, "#94a3b8")
        fig.add_trace(
            go.Scatter(
                x=country_df["year"],
                y=country_df["upper"],
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=country_df["year"],
                y=country_df["lower"],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor=color.replace("#", "rgba(") if False else "rgba(148,163,184,0.08)",
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=country_df["year"],
                y=country_df["smoothed"],
                mode="lines",
                name=country,
                line={"color": color, "width": 2.5},
                hovertemplate="Year %{x}<br>Success %{y:.1f}%<extra></extra>",
            )
        )

    fig.add_hline(
        y=80,
        line_dash="dash",
        line_color="rgba(255,255,255,0.35)",
        annotation_text="Industry Benchmark",
        annotation_position="top left",
    )
    if selected_year is not None:
        fig.add_vrect(x0=selected_year - 0.5, x1=selected_year + 0.5, fillcolor="rgba(255,255,255,0.06)", line_width=0)

    fig.update_xaxes(title="Year")
    fig.update_yaxes(title="Success Rate (%)", range=[0, 100])
    return apply_chart_layout(fig, "Success Rate Over Time")


def build_failure_heatmap(filtered: pd.DataFrame, selected_year: int | None) -> go.Figure:
    if filtered.empty:
        return empty_figure("Failure Analysis Heatmap")

    failure_df = filtered[filtered["MissionStatus"].isin(["Failure", "Partial Failure", "Prelaunch Failure"])].copy()
    if selected_year is not None:
        failure_df = failure_df[failure_df["year"] == selected_year]
    if failure_df.empty:
        return empty_figure("Failure Analysis Heatmap")

    failure_df["decade_bucket"] = (failure_df["year"] // 10 * 10).astype(str) + "s"
    heatmap = (
        failure_df.groupby(["country", "decade_bucket"])
        .size()
        .reset_index(name="failure_count")
    )
    fig = px.density_heatmap(
        heatmap,
        x="decade_bucket",
        y="country",
        z="failure_count",
        color_continuous_scale=[
            [0.0, "#22102f"],
            [0.35, "#5b174a"],
            [0.7, "#8f1d3b"],
            [1.0, "#ef4444"],
        ],
    )
    fig.update_coloraxes(showscale=False)
    fig.update_xaxes(title="Decade")
    fig.update_yaxes(title="")
    return apply_chart_layout(fig, "Failure Analysis Heatmap")


def build_missions_table_data(filtered: pd.DataFrame, selected_year: int | None) -> tuple[list[dict[str, object]], str]:
    if filtered.empty:
        return [], "No missions in the current selection."

    table_df = filtered.copy()
    if selected_year is not None:
        table_df = table_df[table_df["year"] == selected_year]
    table_df = table_df.sort_values(["Date", "Mission"], ascending=[False, True]).copy()
    table_df["Price"] = table_df["Price"].apply(format_money)
    table_df["Status"] = table_df["MissionStatus"]
    table_df["Year"] = table_df["year"].astype(int)
    table_df = table_df[["Year", "Mission", "Company", "Rocket", "Location", "Status", "Price"]]
    note = "Showing all filtered missions."
    if selected_year is not None:
        note = f"Filtered by the launches chart selection for {selected_year}."
    return table_df.to_dict("records"), note


def build_rocket_summary(filtered: pd.DataFrame) -> pd.DataFrame:
    if filtered.empty:
        return pd.DataFrame(
            columns=["Rocket", "Company", "Country", "Total Launches", "Success Rate", "First Launch", "Last Launch", "Status"]
        )

    summary = (
        filtered.assign(is_success=filtered["MissionStatus"].eq("Success"))
        .groupby("Rocket")
        .agg(
            Company=("Company", lambda series: series.mode().iloc[0]),
            Country=("country", lambda series: series.mode().iloc[0]),
            Total_Launches=("Rocket", "size"),
            Success_Rate=("is_success", "mean"),
            First_Launch=("year", "min"),
            Last_Launch=("year", "max"),
            Status=("RocketStatus", lambda series: series.mode().iloc[0]),
        )
        .reset_index()
        .sort_values(["Total_Launches", "Success_Rate"], ascending=[False, False])
    )
    summary["Success Rate"] = summary["Success_Rate"] * 100
    summary["Total Launches"] = summary["Total_Launches"].astype(int)
    summary["First Launch"] = summary["First_Launch"].astype(int)
    summary["Last Launch"] = summary["Last_Launch"].astype(int)
    summary = summary.rename(columns={"Country": "Country", "Company": "Company", "Status": "Status"})
    return summary[
        ["Rocket", "Company", "Country", "Total Launches", "Success Rate", "First Launch", "Last Launch", "Status"]
    ].reset_index(drop=True)


def build_hall_of_fame(summary: pd.DataFrame) -> list[html.Div]:
    if summary.empty:
        return [html.Div("No rockets available for the selected filters.", className="empty-copy")]

    top_six = summary.head(6)
    max_launches = max(int(top_six["Total Launches"].max()), 1)
    cards: list[html.Div] = []
    for _, row in top_six.iterrows():
        accent = ALL_COUNTRY_COLORS.get(str(row["Country"]), ACCENT_BLUE)
        width = f"{int((float(row['Total Launches']) / max_launches) * 100)}%"
        badge_color = success_color(float(row["Success Rate"]))
        cards.append(
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(str(row["Rocket"]), className="hof-title"),
                            html.Span(str(row["Status"]), className="badge", style={"background": f"{accent}22", "color": accent}),
                        ],
                        className="hof-header",
                    ),
                    html.Div(className="usage-bar-shell", children=[html.Div(className="usage-bar-fill", style={"width": width, "background": accent})]),
                    html.Div(f"{int(row['Total Launches']):,} launches", className="hof-stat"),
                    html.Div(
                        [
                            html.Span(f"{float(row['Success Rate']):.1f}% success", className="badge", style={"background": f"{badge_color}22", "color": badge_color}),
                            html.Span(f"Last flew {int(row['Last Launch'])}", className="badge muted-badge"),
                        ],
                        className="hof-badges",
                    ),
                    html.Div(f"{row['Company']} • {row['Country']}", className="metric-subtitle"),
                ],
                className="hof-card",
            )
        )
    return cards


def detect_first_events(filtered: pd.DataFrame) -> pd.DataFrame:
    if filtered.empty:
        return pd.DataFrame(columns=["date", "country", "title", "description", "filter_group"])

    country_firsts = (
        filtered.sort_values("Date")
        .groupby("country", as_index=False)
        .first()[["country", "Date", "Mission", "Rocket"]]
        .rename(columns={"Date": "date", "Mission": "title"})
    )
    country_firsts["description"] = "First recorded launch in this dataset"
    country_firsts["filter_group"] = country_firsts["country"].map(
        lambda value: "ussr" if value == "USSR/Russia" else "usa" if value == "USA" else "modern"
    )

    company_firsts = (
        filtered.sort_values("Date")
        .groupby("Company", as_index=False)
        .first()[["Company", "country", "Date", "Mission"]]
    )
    company_firsts = company_firsts[company_firsts["Company"].isin(["SpaceX", "ISRO", "CASC", "JAXA"])]
    company_firsts = company_firsts.rename(columns={"Date": "date", "Mission": "title"})
    company_firsts["description"] = company_firsts["Company"] + " first launch in this dataset"
    company_firsts["filter_group"] = "modern"

    events = pd.concat(
        [
            country_firsts[["date", "country", "title", "description", "filter_group"]],
            company_firsts[["date", "country", "title", "description", "filter_group"]],
        ],
        ignore_index=True,
    )
    events["date"] = pd.to_datetime(events["date"])
    return events.drop_duplicates(subset=["date", "country", "title"]).sort_values("date").reset_index(drop=True)


def build_timeline_cards(filtered: pd.DataFrame, timeline_filter: str) -> list[html.Div]:
    hardcoded = pd.DataFrame(TIMELINE_MILESTONES)
    hardcoded["date"] = pd.to_datetime(hardcoded["date"])
    detected = detect_first_events(filtered)
    events = pd.concat([hardcoded, detected], ignore_index=True, sort=False).sort_values("date").reset_index(drop=True)

    if timeline_filter == "ussr":
        events = events[events["country"].eq("USSR/Russia")]
    elif timeline_filter == "usa":
        events = events[events["country"].eq("USA")]
    elif timeline_filter == "modern":
        events = events[events["date"].dt.year >= 2000]

    if events.empty:
        return [html.Div("No timeline events match the current filters.", className="empty-copy")]

    cards: list[html.Div] = []
    for index, row in events.iterrows():
        country = str(row["country"])
        accent = ALL_COUNTRY_COLORS.get(country, "#94a3b8")
        side = "left" if index % 2 == 0 else "right"
        card = html.Div(
            [
                html.Div(row["date"].strftime("%Y-%m-%d"), className="timeline-date", style={"color": accent}),
                html.Div(str(row["title"]), className="timeline-title"),
                html.Div(str(row["description"]), className="timeline-description"),
                html.Div(country, className="timeline-country", style={"color": accent}),
            ],
            className="timeline-card",
            style={"borderLeft": f"3px solid {accent}"},
        )
        cards.append(
            html.Div(
                [
                    card if side == "left" else html.Div(),
                    html.Div(className="timeline-dot", style={"backgroundColor": accent}),
                    card if side == "right" else html.Div(),
                ],
                className="timeline-row",
            )
        )
    return cards


configure_logging()
register_template()
MISSIONS_DF = ensure_dataset()
MISSIONS_DF["Date"] = pd.to_datetime(MISSIONS_DF["Date"], errors="coerce")
MISSIONS_DF = MISSIONS_DF.dropna(subset=["Date"]).sort_values(["Date", "Mission"]).reset_index(drop=True)
YEAR_MIN = int(MISSIONS_DF["year"].min()) if not MISSIONS_DF.empty else 1957
YEAR_MAX = int(MISSIONS_DF["year"].max()) if not MISSIONS_DF.empty else 2020
AVAILABLE_COUNTRIES = [country for country in COUNTRY_ORDER if country in MISSIONS_DF["country"].unique()]
MISSION_STATUSES = [status for status in ["Success", "Partial Failure", "Failure", "Prelaunch Failure"] if status in MISSIONS_DF["MissionStatus"].unique()]
COUNTRY_SELECTOR_OPTIONS = [{"label": country, "value": country} for country in AVAILABLE_COUNTRIES]

app = Dash(__name__, external_stylesheets=[], suppress_callback_exceptions=True)
app.title = "Space Race Analytics"
app.index_string = f"""
<!DOCTYPE html>
<html>
    <head>
        {{%metas%}}
        <title>{{%title%}}</title>
        {{%favicon%}}
        {{%css%}}
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Orbitron:wght@500;700;800&display=swap');
            * {{ box-sizing: border-box; }}
            html, body {{ margin: 0; padding: 0; background:
                radial-gradient(circle at top left, rgba(79,142,247,0.16), transparent 28%),
                radial-gradient(circle at top right, rgba(167,139,250,0.12), transparent 26%),
                linear-gradient(180deg, {BG_PRIMARY} 0%, #070b14 100%);
                color: {TEXT_PRIMARY};
                font-family: 'Inter', system-ui, sans-serif;
                min-height: 100%;
            }}
            body::before {{
                content: "";
                position: fixed;
                inset: 0;
                pointer-events: none;
                background-image:
                    radial-gradient(circle at 20% 20%, rgba(255,255,255,0.08) 0 1px, transparent 1px),
                    radial-gradient(circle at 70% 30%, rgba(255,255,255,0.06) 0 1px, transparent 1px),
                    radial-gradient(circle at 40% 75%, rgba(255,255,255,0.05) 0 1px, transparent 1px);
                background-size: 180px 180px, 220px 220px, 260px 260px;
                opacity: 0.55;
            }}
            #react-entry-point, .app-shell {{ min-height: 100vh; }}
            .app-shell {{ position: relative; }}
            .sidebar {{
                position: fixed;
                inset: 0 auto 0 0;
                width: 300px;
                overflow-y: auto;
                padding: 28px 22px;
                background: linear-gradient(180deg, {BG_SIDEBAR} 0%, rgba(13,19,33,0.94) 100%);
                border-right: 1px solid {BORDER};
                box-shadow: 12px 0 35px rgba(0,0,0,0.22);
                z-index: 10;
            }}
            .sidebar-title {{
                font-family: 'Orbitron', sans-serif;
                font-size: 28px;
                line-height: 1.15;
                letter-spacing: 0.12em;
                text-shadow: 0 0 18px rgba(79,142,247,0.42), 0 0 32px rgba(167,139,250,0.18);
                margin: 0;
            }}
            .sidebar-subtitle, .metric-subtitle, .timeline-description, .live-stat-copy, .tab-copy, .empty-copy {{
                color: {TEXT_MUTED};
            }}
            .divider {{
                height: 1px;
                margin: 18px 0 22px;
                background: linear-gradient(90deg, transparent, {BORDER}, transparent);
            }}
            .filter-block {{ margin-bottom: 22px; }}
            .filter-label {{
                display: block;
                font-size: 12px;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                color: #94a3b8;
                margin-bottom: 10px;
            }}
            .country-label {{
                display: inline-flex;
                align-items: center;
                gap: 8px;
            }}
            .country-dot {{
                width: 10px;
                height: 10px;
                border-radius: 999px;
                box-shadow: 0 0 10px rgba(255,255,255,0.12);
            }}
            .space-dropdown .Select-control,
            .space-dropdown .Select-menu-outer,
            .space-dropdown .Select-menu {{
                background: {BG_CARD} !important;
                border-color: {BORDER} !important;
                color: {TEXT_PRIMARY} !important;
            }}
            .space-dropdown .Select-value-label,
            .space-dropdown .Select-placeholder,
            .space-dropdown .VirtualizedSelectOption {{
                color: {TEXT_PRIMARY} !important;
            }}
            .sidebar .rc-slider-track {{ background: linear-gradient(90deg, {ACCENT_BLUE}, {ACCENT_PURPLE}); }}
            .sidebar .rc-slider-rail {{ background: rgba(255,255,255,0.08); }}
            .sidebar .rc-slider-handle {{
                border-color: {ACCENT_BLUE};
                background: {TEXT_PRIMARY};
                box-shadow: 0 0 0 4px rgba(79,142,247,0.14);
            }}
            .sidebar .rc-slider-mark-text {{ color: {TEXT_MUTED}; font-size: 11px; }}
            .sidebar .rc-slider-tooltip-inner {{ background: {BG_CARD}; border: 1px solid {BORDER}; }}
            .sidebar .rc-slider-tooltip-arrow {{ border-top-color: {BG_CARD}; }}
            .country-checklist label, .decade-radio label {{
                display: block;
                margin-bottom: 8px;
                padding: 8px 10px;
                border: 1px solid transparent;
                border-radius: 12px;
                transition: background 0.2s ease, border-color 0.2s ease;
            }}
            .country-checklist label:hover, .decade-radio label:hover {{
                background: rgba(255,255,255,0.03);
                border-color: rgba(255,255,255,0.05);
            }}
            .country-checklist input, .decade-radio input {{
                margin-right: 10px;
                accent-color: {ACCENT_BLUE};
            }}
            .country-pills {{
                display: flex;
                gap: 12px;
                flex-wrap: wrap;
                margin-bottom: 20px;
            }}
            .country-pills label {{
                padding: 10px 16px;
                border-radius: 999px;
                border: 1px solid {BORDER};
                background: rgba(255,255,255,0.03);
                cursor: pointer;
            }}
            .country-pills input {{
                margin-right: 8px;
                accent-color: {ACCENT_BLUE};
            }}
            .reset-button, .timeline-button {{
                width: 100%;
                border: 0;
                border-radius: 14px;
                padding: 12px 16px;
                color: white;
                font-weight: 700;
                cursor: pointer;
                background: linear-gradient(135deg, {ACCENT_BLUE}, {ACCENT_PURPLE});
                box-shadow: 0 10px 22px rgba(79,142,247,0.18);
            }}
            .timeline-button {{
                width: auto;
                min-width: 120px;
                background: rgba(255,255,255,0.04);
                border: 1px solid {BORDER};
                box-shadow: none;
            }}
            .timeline-button.active {{
                background: linear-gradient(135deg, {ACCENT_BLUE}, {ACCENT_PURPLE});
                border-color: transparent;
            }}
            .live-stats {{
                margin-top: 26px;
                padding: 16px;
                border-radius: 16px;
                background: rgba(255,255,255,0.03);
                border: 1px solid {BORDER};
            }}
            .main-content {{
                margin-left: 300px;
                padding: 24px 28px 32px;
            }}
            .space-tabs {{
                background: transparent !important;
                border: 0 !important;
            }}
            .space-tabs .tab {{
                background: rgba(255,255,255,0.02) !important;
                border: 1px solid {BORDER} !important;
                color: {TEXT_MUTED} !important;
                padding: 14px 18px !important;
                border-radius: 14px 14px 0 0 !important;
            }}
            .space-tabs .tab--selected {{
                background: {BG_CARD} !important;
                color: {TEXT_PRIMARY} !important;
                box-shadow: inset 0 2px 0 {ACCENT_BLUE};
            }}
            .tab-page {{ padding-top: 22px; }}
            .grid-5 {{
                display: grid;
                grid-template-columns: repeat(5, minmax(0, 1fr));
                gap: 16px;
            }}
            .grid-4 {{
                display: grid;
                grid-template-columns: repeat(4, minmax(0, 1fr));
                gap: 16px;
            }}
            .row-2-60 {{
                display: grid;
                grid-template-columns: 1.5fr 1fr;
                gap: 18px;
                margin-top: 18px;
            }}
            .row-2 {{
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 18px;
                margin-top: 18px;
            }}
            .card-shell, .table-shell, .timeline-shell {{
                background: linear-gradient(180deg, rgba(26,34,53,0.94), rgba(17,24,39,0.94));
                border: 1px solid {BORDER};
                border-radius: 20px;
                padding: 18px;
                box-shadow: 0 18px 35px rgba(0,0,0,0.18);
            }}
            .metric-card {{
                background: linear-gradient(180deg, rgba(26,34,53,0.96), rgba(17,24,39,0.96));
                border: 1px solid {BORDER};
                border-radius: 18px;
                padding: 18px;
                min-height: 128px;
                box-shadow: 0 14px 28px rgba(0,0,0,0.18);
            }}
            .compact-card {{ min-height: 112px; }}
            .metric-title {{
                text-transform: uppercase;
                letter-spacing: 0.08em;
                font-size: 12px;
                color: #94a3b8;
                margin-bottom: 14px;
            }}
            .metric-value {{
                font-size: 28px;
                font-weight: 800;
                margin-bottom: 10px;
                transition: color 0.2s ease, transform 0.2s ease;
            }}
            .graph-card {{ min-height: 360px; }}
            .graph-card.tall {{ min-height: 420px; }}
            .timeline-actions {{
                display: flex;
                gap: 12px;
                flex-wrap: wrap;
                margin-bottom: 18px;
            }}
            .timeline-container {{
                position: relative;
                padding: 10px 0;
            }}
            .timeline-container::before {{
                content: "";
                position: absolute;
                left: 50%;
                top: 0;
                bottom: 0;
                width: 2px;
                background: linear-gradient(180deg, transparent, {BORDER}, transparent);
                transform: translateX(-50%);
            }}
            .timeline-row {{
                position: relative;
                display: grid;
                grid-template-columns: 1fr 44px 1fr;
                gap: 18px;
                align-items: center;
                margin: 18px 0;
            }}
            .timeline-dot {{
                width: 18px;
                height: 18px;
                border-radius: 999px;
                margin: 0 auto;
                border: 3px solid {BG_PRIMARY};
                box-shadow: 0 0 16px rgba(255,255,255,0.12);
            }}
            .timeline-card {{
                background: rgba(17,24,39,0.84);
                border: 1px solid {BORDER};
                border-radius: 18px;
                padding: 16px;
            }}
            .timeline-date {{
                font-size: 13px;
                font-weight: 700;
                letter-spacing: 0.08em;
                margin-bottom: 8px;
            }}
            .timeline-title {{
                font-size: 18px;
                font-weight: 700;
                margin-bottom: 8px;
            }}
            .timeline-country {{
                margin-top: 12px;
                font-weight: 700;
            }}
            .hof-grid {{
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 16px;
            }}
            .hof-card {{
                background: linear-gradient(180deg, rgba(26,34,53,0.96), rgba(17,24,39,0.96));
                border: 1px solid {BORDER};
                border-radius: 18px;
                padding: 18px;
                min-height: 188px;
            }}
            .hof-header, .hof-badges {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 12px;
            }}
            .hof-title {{
                font-size: 22px;
                font-weight: 800;
                margin-bottom: 14px;
            }}
            .usage-bar-shell {{
                width: 100%;
                height: 10px;
                border-radius: 999px;
                overflow: hidden;
                background: rgba(255,255,255,0.06);
                margin-bottom: 14px;
            }}
            .usage-bar-fill {{ height: 100%; border-radius: 999px; }}
            .hof-stat {{ font-size: 16px; font-weight: 700; margin-bottom: 14px; }}
            .badge {{
                display: inline-flex;
                align-items: center;
                justify-content: center;
                padding: 5px 10px;
                border-radius: 999px;
                font-size: 12px;
                font-weight: 700;
            }}
            .muted-badge {{
                background: rgba(148,163,184,0.12);
                color: #cbd5e1;
            }}
            @media (max-width: 1280px) {{
                .grid-5 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
                .grid-4 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
                .hof-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
            }}
            @media (max-width: 960px) {{
                .sidebar {{
                    position: relative;
                    width: 100%;
                    inset: auto;
                    box-shadow: none;
                }}
                .main-content {{ margin-left: 0; padding: 18px; }}
                .row-2-60, .row-2, .grid-5, .grid-4, .hof-grid {{
                    grid-template-columns: 1fr;
                }}
                .timeline-container::before {{ left: 22px; }}
                .timeline-row {{
                    grid-template-columns: 24px 1fr;
                }}
                .timeline-row > div:first-child:empty {{ display: none; }}
                .timeline-row > div:last-child:empty {{ display: none; }}
            }}
        </style>
    </head>
    <body>
        {{%app_entry%}}
        <footer>
            {{%config%}}
            {{%scripts%}}
            {{%renderer%}}
        </footer>
    </body>
</html>
"""

app.layout = html.Div(
    className="app-shell",
    children=[
        dcc.Store(id="filtered-data", storage_type="memory"),
        dcc.Store(id="year-filter-store", storage_type="memory"),
        html.Div(
            className="sidebar",
            children=[
                html.H1("SPACE RACE ANALYTICS 🚀", className="sidebar-title"),
                html.Div("Mission data 1957 – 2020", className="sidebar-subtitle"),
                html.Div(className="divider"),
                html.Div(
                    className="filter-block",
                    children=[
                        html.Label("Year Range", className="filter-label"),
                        dcc.RangeSlider(
                            id="year-range",
                            min=YEAR_MIN,
                            max=YEAR_MAX,
                            value=[YEAR_MIN, YEAR_MAX],
                            marks={year: str(year) for year in range(YEAR_MIN, YEAR_MAX + 1, 10)},
                            step=1,
                            tooltip={"placement": "bottom", "always_visible": False},
                        ),
                    ],
                ),
                html.Div(
                    className="filter-block",
                    children=[
                        html.Label("Countries", className="filter-label"),
                        dcc.Checklist(
                            id="country-filter",
                            options=make_country_options(AVAILABLE_COUNTRIES),
                            value=AVAILABLE_COUNTRIES,
                            className="country-checklist",
                        ),
                    ],
                ),
                html.Div(
                    className="filter-block",
                    children=[
                        html.Label("Mission Status", className="filter-label"),
                        dcc.Dropdown(
                            id="mission-status-filter",
                            options=[{"label": status, "value": status} for status in MISSION_STATUSES],
                            value=MISSION_STATUSES,
                            multi=True,
                            clearable=False,
                            className="space-dropdown",
                        ),
                    ],
                ),
                html.Div(
                    className="filter-block",
                    children=[
                        html.Label("Decade", className="filter-label"),
                        dcc.RadioItems(
                            id="decade-filter",
                            options=[
                                {"label": "All", "value": "all"},
                                {"label": "Cold War Era", "value": "cold_war"},
                                {"label": "Post Cold War", "value": "post_cold_war"},
                                {"label": "Modern", "value": "modern"},
                            ],
                            value="all",
                            className="decade-radio",
                        ),
                    ],
                ),
                html.Button("Reset Filters", id="reset-filters", n_clicks=0, className="reset-button"),
                html.Div(id="sidebar-live-stats", className="live-stats"),
            ],
        ),
        html.Div(
            className="main-content",
            children=[
                dcc.Tabs(
                    id="main-tabs",
                    value="overview",
                    className="space-tabs",
                    children=[
                        dcc.Tab(
                            label="Overview",
                            value="overview",
                            children=[
                                html.Div(
                                    className="tab-page",
                                    children=[
                                        html.Div(id="overview-kpis", className="grid-5"),
                                        html.Div(
                                            className="row-2-60",
                                            children=[
                                                html.Div(className="card-shell", children=[loading_graph("launches-year-chart", "graph-card tall")]),
                                                html.Div(className="card-shell", children=[loading_graph("launch-sites-map", "graph-card tall")]),
                                            ],
                                        ),
                                        html.Div(className="card-shell", style={"marginTop": "18px"}, children=[loading_graph("cumulative-race-chart", "graph-card tall")]),
                                    ],
                                )
                            ],
                        ),
                        dcc.Tab(
                            label="Country Deep Dive",
                            value="country",
                            children=[
                                html.Div(
                                    className="tab-page",
                                    children=[
                                        html.Div(
                                            className="card-shell",
                                            children=[
                                                html.Label("Country selector", className="filter-label"),
                                                dcc.RadioItems(
                                                    id="country-selector",
                                                    options=COUNTRY_SELECTOR_OPTIONS,
                                                    value=AVAILABLE_COUNTRIES[0] if AVAILABLE_COUNTRIES else None,
                                                    className="country-pills",
                                                ),
                                            ],
                                        ),
                                        html.Div(id="country-stat-grid", className="grid-4", style={"marginTop": "18px"}),
                                        html.Div(
                                            className="row-2",
                                            children=[
                                                html.Div(className="card-shell", children=[loading_graph("country-launches-chart", "graph-card")]),
                                                html.Div(className="card-shell", children=[loading_graph("country-outcomes-chart", "graph-card")]),
                                            ],
                                        ),
                                        html.Div(className="card-shell", style={"marginTop": "18px"}, children=[loading_graph("country-top-rockets-chart", "graph-card tall")]),
                                    ],
                                )
                            ],
                        ),
                        dcc.Tab(
                            label="Mission Outcomes",
                            value="outcomes",
                            children=[
                                html.Div(
                                    className="tab-page",
                                    children=[
                                        html.Div(className="card-shell", children=[loading_graph("ussr-usa-donuts", "graph-card")]),
                                        html.Div(className="card-shell", style={"marginTop": "18px"}, children=[loading_graph("success-trend-chart", "graph-card tall")]),
                                        html.Div(className="card-shell", style={"marginTop": "18px"}, children=[loading_graph("failure-heatmap-chart", "graph-card")]),
                                        html.Div(
                                            className="table-shell",
                                            style={"marginTop": "18px"},
                                            children=[
                                                html.Div(id="outcomes-filter-note", className="tab-copy", style={"marginBottom": "12px"}),
                                                dash_table.DataTable(
                                                    id="missions-table",
                                                    columns=[
                                                        {"name": "Year", "id": "Year"},
                                                        {"name": "Mission", "id": "Mission"},
                                                        {"name": "Company", "id": "Company"},
                                                        {"name": "Rocket", "id": "Rocket"},
                                                        {"name": "Location", "id": "Location"},
                                                        {"name": "Status", "id": "Status"},
                                                        {"name": "Price", "id": "Price"},
                                                    ],
                                                    data=[],
                                                    filter_action="native",
                                                    sort_action="native",
                                                    page_size=12,
                                                    style_table={"overflowX": "auto"},
                                                    style_header={
                                                        "backgroundColor": BG_CARD,
                                                        "color": TEXT_PRIMARY,
                                                        "border": f"1px solid {BORDER}",
                                                        "fontWeight": "700",
                                                    },
                                                    style_data={
                                                        "backgroundColor": BG_SECONDARY,
                                                        "color": TEXT_PRIMARY,
                                                        "border": f"1px solid {BORDER}",
                                                    },
                                                    style_data_conditional=[
                                                        {"if": {"row_index": "odd"}, "backgroundColor": BG_CARD},
                                                        {"if": {"filter_query": '{Status} = "Success"', "column_id": "Status"}, "color": ACCENT_GREEN},
                                                        {"if": {"filter_query": '{Status} = "Failure"', "column_id": "Status"}, "color": "#ef4444"},
                                                        {"if": {"filter_query": '{Status} = "Partial Failure"', "column_id": "Status"}, "color": ACCENT_AMBER},
                                                        {"if": {"filter_query": '{Status} = "Prelaunch Failure"', "column_id": "Status"}, "color": "#fca5a5"},
                                                    ],
                                                ),
                                            ],
                                        ),
                                    ],
                                )
                            ],
                        ),
                        dcc.Tab(
                            label="Timeline",
                            value="timeline",
                            children=[
                                html.Div(
                                    className="tab-page",
                                    children=[
                                        html.Div(
                                            className="timeline-shell",
                                            children=[
                                                html.Div(
                                                    className="timeline-actions",
                                                    children=[
                                                        html.Button("All", id="timeline-all", n_clicks=0, className="timeline-button active"),
                                                        html.Button("USSR Firsts", id="timeline-ussr", n_clicks=0, className="timeline-button"),
                                                        html.Button("USA Firsts", id="timeline-usa", n_clicks=0, className="timeline-button"),
                                                        html.Button("Modern Era", id="timeline-modern", n_clicks=0, className="timeline-button"),
                                                    ],
                                                ),
                                                html.Div(id="timeline-container", className="timeline-container"),
                                            ],
                                        )
                                    ],
                                )
                            ],
                        ),
                        dcc.Tab(
                            label="Rockets",
                            value="rockets",
                            children=[
                                html.Div(
                                    className="tab-page",
                                    children=[
                                        html.Div(id="hall-of-fame-grid", className="hof-grid"),
                                        html.Div(
                                            className="table-shell",
                                            style={"marginTop": "18px"},
                                            children=[
                                                dash_table.DataTable(
                                                    id="rockets-table",
                                                    columns=[
                                                        {"name": "Rocket", "id": "Rocket"},
                                                        {"name": "Company", "id": "Company"},
                                                        {"name": "Country", "id": "Country"},
                                                        {"name": "Total Launches", "id": "Total Launches"},
                                                        {"name": "Success Rate", "id": "Success Rate"},
                                                        {"name": "First Launch", "id": "First Launch"},
                                                        {"name": "Last Launch", "id": "Last Launch"},
                                                        {"name": "Status", "id": "Status"},
                                                    ],
                                                    data=[],
                                                    filter_action="native",
                                                    sort_action="native",
                                                    page_size=15,
                                                    export_format="csv",
                                                    style_table={"overflowX": "auto"},
                                                    style_header={
                                                        "backgroundColor": BG_CARD,
                                                        "color": TEXT_PRIMARY,
                                                        "border": f"1px solid {BORDER}",
                                                        "fontWeight": "700",
                                                    },
                                                    style_data={
                                                        "backgroundColor": BG_SECONDARY,
                                                        "color": TEXT_PRIMARY,
                                                        "border": f"1px solid {BORDER}",
                                                    },
                                                    style_data_conditional=[{"if": {"row_index": "odd"}, "backgroundColor": BG_CARD}],
                                                )
                                            ],
                                        ),
                                    ],
                                )
                            ],
                        ),
                    ],
                )
            ],
        ),
    ],
)


@callback(
    Output("year-range", "value"),
    Output("country-filter", "value"),
    Output("mission-status-filter", "value"),
    Output("decade-filter", "value"),
    Input("reset-filters", "n_clicks"),
    prevent_initial_call=False,
)
def reset_filters(n_clicks: int) -> tuple[object, object, object, object]:
    if not n_clicks:
        return no_update, no_update, no_update, no_update
    return [YEAR_MIN, YEAR_MAX], AVAILABLE_COUNTRIES, MISSION_STATUSES, "all"


@callback(
    Output("filtered-data", "data"),
    Output("launches-year-chart", "figure"),
    Output("launch-sites-map", "figure"),
    Output("cumulative-race-chart", "figure"),
    Output("sidebar-live-stats", "children"),
    Input("year-range", "value"),
    Input("country-filter", "value"),
    Input("mission-status-filter", "value"),
    Input("decade-filter", "value"),
    prevent_initial_call=False,
)
def update_main_filters(
    year_range: list[int],
    countries: list[str],
    mission_statuses: list[str],
    decade: str,
) -> tuple[str, go.Figure, go.Figure, go.Figure, html.Div]:
    filtered = apply_sidebar_filters(MISSIONS_DF, year_range, countries, mission_statuses, decade)
    if filtered.empty:
        stats = html.Div(
            [
                html.Div("0 visible missions", className="live-stat-value"),
                html.Div("No dates match the current filters.", className="live-stat-copy"),
            ]
        )
    else:
        stats = html.Div(
            [
                html.Div(f"{len(filtered):,} visible missions", className="live-stat-value"),
                html.Div(
                    f"{filtered['Date'].min().date()} to {filtered['Date'].max().date()}",
                    className="live-stat-copy",
                ),
            ]
        )
    return (
        serialize_df(filtered),
        build_overview_launches_chart(filtered),
        build_world_map(filtered),
        build_cumulative_chart(filtered),
        stats,
    )


@callback(
    Output("year-filter-store", "data"),
    Input("launches-year-chart", "clickData"),
    Input("reset-filters", "n_clicks"),
    State("year-filter-store", "data"),
    prevent_initial_call=False,
)
def update_year_filter(click_data: dict | None, reset_clicks: int, current_year: int | None) -> int | None:
    triggered = ctx.triggered_id
    if triggered == "reset-filters":
        return None
    if click_data and click_data.get("points"):
        point = click_data["points"][0]
        selected_year = point.get("x")
        return int(selected_year) if selected_year is not None else current_year
    return current_year


@callback(
    Output("overview-kpis", "children"),
    Input("filtered-data", "data"),
    prevent_initial_call=False,
)
def update_kpis(filtered_payload: str | None) -> list[html.Div]:
    filtered = deserialize_df(filtered_payload)
    return build_kpi_cards(filtered)


@callback(
    Output("country-stat-grid", "children"),
    Output("country-launches-chart", "figure"),
    Output("country-outcomes-chart", "figure"),
    Output("country-top-rockets-chart", "figure"),
    Input("country-selector", "value"),
    Input("filtered-data", "data"),
    prevent_initial_call=False,
)
def update_country_deep_dive(selected_country: str | None, filtered_payload: str | None) -> tuple[list[html.Div], go.Figure, go.Figure, go.Figure]:
    filtered = deserialize_df(filtered_payload)
    filtered, country_column = prepare_filtered_frame(filtered)
    country = selected_country or (AVAILABLE_COUNTRIES[0] if AVAILABLE_COUNTRIES else "USA")
    if country_column:
        country_df = filtered[filtered[country_column] == country]
    else:
        print("Column 'country' not found")
        country_df = pd.DataFrame(columns=filtered.columns)
    return (
        build_country_cards(country_df, country),
        build_country_launches_chart(country_df, country),
        build_country_outcomes_chart(country_df, country),
        build_top_rockets_country_chart(country_df, country),
    )


@callback(
    Output("ussr-usa-donuts", "figure"),
    Output("success-trend-chart", "figure"),
    Output("failure-heatmap-chart", "figure"),
    Output("missions-table", "data"),
    Output("outcomes-filter-note", "children"),
    Input("filtered-data", "data"),
    Input("year-filter-store", "data"),
    prevent_initial_call=False,
)
def update_outcomes_tab(filtered_payload: str | None, selected_year: int | None) -> tuple[go.Figure, go.Figure, go.Figure, list[dict[str, object]], str]:
    filtered = deserialize_df(filtered_payload)
    table_data, note = build_missions_table_data(filtered, selected_year)
    return (
        build_usa_ussr_donuts(filtered, selected_year),
        build_success_rate_trend(filtered, selected_year),
        build_failure_heatmap(filtered, selected_year),
        table_data,
        note,
    )


@callback(
    Output("hall-of-fame-grid", "children"),
    Output("rockets-table", "data"),
    Input("filtered-data", "data"),
    prevent_initial_call=False,
)
def update_rockets_tab(filtered_payload: str | None) -> tuple[list[html.Div], list[dict[str, object]]]:
    filtered = deserialize_df(filtered_payload)
    summary = build_rocket_summary(filtered)
    rockets_table = summary.copy()
    if not rockets_table.empty:
        rockets_table["Success Rate"] = rockets_table["Success Rate"].map(lambda value: f"{float(value):.1f}%")
    return build_hall_of_fame(summary), rockets_table.to_dict("records")


@callback(
    Output("timeline-container", "children"),
    Output("timeline-all", "className"),
    Output("timeline-ussr", "className"),
    Output("timeline-usa", "className"),
    Output("timeline-modern", "className"),
    Input("timeline-all", "n_clicks"),
    Input("timeline-ussr", "n_clicks"),
    Input("timeline-usa", "n_clicks"),
    Input("timeline-modern", "n_clicks"),
    Input("filtered-data", "data"),
    prevent_initial_call=False,
)
def update_timeline(
    all_clicks: int,
    ussr_clicks: int,
    usa_clicks: int,
    modern_clicks: int,
    filtered_payload: str | None,
) -> tuple[list[html.Div], str, str, str, str]:
    filtered = deserialize_df(filtered_payload)
    triggered = ctx.triggered_id
    timeline_filter = "all"
    if triggered in {"timeline-ussr", "timeline-usa", "timeline-modern"}:
        timeline_filter = triggered.replace("timeline-", "")

    classes = {
        "all": "timeline-button active" if timeline_filter == "all" else "timeline-button",
        "ussr": "timeline-button active" if timeline_filter == "ussr" else "timeline-button",
        "usa": "timeline-button active" if timeline_filter == "usa" else "timeline-button",
        "modern": "timeline-button active" if timeline_filter == "modern" else "timeline-button",
    }
    return (
        build_timeline_cards(filtered, timeline_filter),
        classes["all"],
        classes["ussr"],
        classes["usa"],
        classes["modern"],
    )


if __name__ == "__main__":
    LOGGER.info("Starting Space Race Analytics dashboard on http://127.0.0.1:8050")
    app.run(debug=True, port=8050)
