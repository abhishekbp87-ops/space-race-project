# Space Race Data Analysis

## Project Overview

This project analyzes global launch activity using the Kaggle dataset **Space Missions 1957-2020** and a curated milestones timeline for NASA, Roscosmos, and ISRO. It includes a modular ingestion and cleaning pipeline, reusable analytics functions, static visualizations, a Plotly Dash dashboard, an exploratory notebook, and pytest coverage for the analysis layer.

## Project Structure

```text
space_race/
├── data/
│   ├── raw/
│   │   ├── milestones.json
│   │   └── space_missions.csv   <- add this file manually
│   └── processed/
├── notebooks/
│   └── eda.ipynb
├── src/
│   ├── __init__.py
│   ├── ingest.py
│   ├── clean.py
│   ├── analysis.py
│   └── visualize.py
├── dashboard/
│   └── app.py
├── tests/
│   └── test_analysis.py
├── requirements.txt
└── README.md
```

## Setup

Create a virtual environment and install dependencies:

```powershell
cd D:\pythonspace\space_race
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Dataset

1. Download **Space Missions 1957-2020** from Kaggle.
2. Save the CSV as `D:\pythonspace\space_race\data\raw\space_missions.csv`.
3. The curated milestones file is already included at `D:\pythonspace\space_race\data\raw\milestones.json`.

Dataset citation:

- Omkargurav. *Space Missions 1957-2020*. Kaggle. [https://www.kaggle.com/datasets/agirlcoding/all-space-missions-from-1957](https://www.kaggle.com/datasets/agirlcoding/all-space-missions-from-1957)

## How To Run

Run ingestion:

```powershell
python src/ingest.py
```

Run cleaning:

```powershell
python src/clean.py
```

Run the dashboard:

```powershell
python dashboard/app.py
```

Optional analysis and figure generation:

```powershell
python src/analysis.py
python src/visualize.py
```

Run tests:

```powershell
pytest
```

## Dashboard Highlights

- Sidebar filters for year range, country selection, and mission status
- KPI cards for launches, success rate, active countries, and average launches per year
- Country comparison views for USA, USSR/Russia, and India
- Interactive donut charts filtered by bar click selections
- Timeline view driven by curated milestones
- Searchable and sortable rockets table

## Screenshots

- `[Placeholder] Add dashboard overview screenshot here`
- `[Placeholder] Add country deep-dive screenshot here`
- `[Placeholder] Add mission outcomes screenshot here`

## Notes

- `src/ingest.py`, `src/clean.py`, `src/analysis.py`, and `src/visualize.py` are all runnable independently.
- Processed files are written to `data/processed/`.
- The dashboard prefers `missions_clean.parquet` and falls back to `missions.parquet` if needed.

