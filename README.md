# NBA Player DNA

A data pipeline and machine learning project that clusters NBA players
into archetypes and scores how well any player fits a given team's roster.

## What it does

- Pulls traditional and advanced stats for 500+ NBA players via nba_api
- Stores all data in a structured SQLite database
- Applies PCA + K-Means clustering to identify player archetypes
- Scores roster fit so teams can find their best free agent targets
- Interactive Streamlit dashboard with player search, shot charts, and a team analyzer

## Tech stack

Python · SQLite · scikit-learn · Plotly · Streamlit · nba_api

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python day1_setup.py
```

## Project structure

```
pipeline/       data ingestion scripts
database/       db utilities and nba.db
ml/             feature engineering, clustering, fit scoring
dashboard/      Streamlit app
notebooks/      EDA
```