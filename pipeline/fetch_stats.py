"""
pipeline/fetch_stats.py

Pulls traditional and advanced per-game stats for every active NBA
player across all configured seasons using the LeagueDashPlayerStats
endpoint and writes them to the SQLite database.

Usage:
    from pipeline.fetch_stats import fetch_all_stats
    fetch_all_stats()
"""

import logging
import sqlite3
import time
from pathlib import Path
from typing import Optional

import pandas as pd
from nba_api.stats.endpoints import leaguedashplayerstats

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    DB_PATH, SEASONS, API_HEADERS,
    API_SLEEP_STATS, MIN_GAMES,
)

logger = logging.getLogger(__name__)

# column mappings: API name → schema name
_TRAD_COLS = {
    "PLAYER_ID":         "player_id",
    "TEAM_ID":           "team_id",
    "TEAM_ABBREVIATION": "team_abbr",
    "GP":                "gp",
    "MIN":               "min",
    "PTS":               "pts",
    "REB":               "reb",
    "AST":               "ast",
    "STL":               "stl",
    "BLK":               "blk",
    "TOV":               "tov",
    "FGM":               "fgm",
    "FGA":               "fga",
    "FG_PCT":            "fg_pct",
    "FG3M":              "fg3m",
    "FG3A":              "fg3a",
    "FG3_PCT":           "fg3_pct",
    "FTM":               "ftm",
    "FTA":               "fta",
    "FT_PCT":            "ft_pct",
    "OREB":              "oreb",
    "DREB":              "dreb",
    "PLUS_MINUS":        "plus_minus",
}

_ADV_COLS = {
    "PLAYER_ID":    "player_id",
    "TEAM_ID":      "team_id",
    "GP":           "gp",
    "MIN":          "min",
    "OFF_RATING":   "off_rating",
    "DEF_RATING":   "def_rating",
    "NET_RATING":   "net_rating",
    "AST_PCT":      "ast_pct",
    "AST_TO":       "ast_to_ratio",
    "OREB_PCT":     "oreb_pct",
    "DREB_PCT":     "dreb_pct",
    "REB_PCT":      "reb_pct",
    "TM_TOV_PCT":   "to_ratio",
    "EFG_PCT":      "efg_pct",
    "TS_PCT":       "ts_pct",
    "USG_PCT":      "usg_pct",
    "PACE":         "pace",
    "PIE":          "pie",
}


# ─────────────────────────────────────────────
# DB HELPER
# ─────────────────────────────────────────────

def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# ─────────────────────────────────────────────
# TRADITIONAL STATS
# ─────────────────────────────────────────────

def fetch_traditional_stats(season: str) -> int:
    """
    Pull per-game traditional stats for all players in a given season
    and write them to the traditional_stats table.

    Args:
        season: NBA season string, e.g. "2023-24".

    Returns:
        Number of rows written.
    """
    logger.info(f"Fetching traditional stats — {season}...")
    time.sleep(API_SLEEP_STATS)

    endpoint = leaguedashplayerstats.LeagueDashPlayerStats(
        season=season,
        per_mode_detailed="PerGame",
        measure_type_detailed_defense="Base",
        season_type_all_star="Regular Season",
        headers=API_HEADERS,
        timeout=120,
    )
    df = endpoint.get_data_frames()[0]
    df = df.rename(columns=_TRAD_COLS)
    df["season"] = season

    # fill missing shooting pcts with 0 (player never attempted that shot type)
    for col in ["fg3_pct", "ft_pct"]:
        if col in df.columns:
            df[col] = df[col].fillna(0.0)

    keep = ["player_id", "season", "team_id", "team_abbr", "gp", "min",
            "pts", "reb", "ast", "stl", "blk", "tov",
            "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "plus_minus"]
    df = df[[c for c in keep if c in df.columns]]
    df = df[df["gp"] >= MIN_GAMES]

    with _get_conn() as conn:
        for _, row in df.iterrows():
            conn.execute(
                f"""INSERT OR IGNORE INTO traditional_stats
                        ({','.join(keep)})
                    VALUES ({','.join(['?'] * len(keep))})""",
                tuple(row.get(c) for c in keep),
            )
        conn.commit()

    logger.info(f"  Wrote {len(df)} rows for {season}.")
    return len(df)


# ─────────────────────────────────────────────
# ADVANCED STATS
# ─────────────────────────────────────────────

def fetch_advanced_stats(season: str) -> int:
    """
    Pull per-game advanced metrics for all players in a given season
    and write them to the advanced_stats table.

    Args:
        season: NBA season string, e.g. "2023-24".

    Returns:
        Number of rows written.
    """
    logger.info(f"Fetching advanced stats — {season}...")
    time.sleep(API_SLEEP_STATS)

    endpoint = leaguedashplayerstats.LeagueDashPlayerStats(
        season=season,
        per_mode_detailed="PerGame",
        measure_type_detailed_defense="Advanced",
        season_type_all_star="Regular Season",
        headers=API_HEADERS,
        timeout=120,
    )
    df = endpoint.get_data_frames()[0]
    df = df.rename(columns=_ADV_COLS)
    df["season"] = season

    keep = ["player_id", "season", "team_id", "gp", "min",
            "off_rating", "def_rating", "net_rating",
            "ast_pct", "ast_to_ratio", "oreb_pct", "dreb_pct", "reb_pct",
            "to_ratio", "efg_pct", "ts_pct", "usg_pct", "pace", "pie"]
    df = df[[c for c in keep if c in df.columns]]
    df = df[df["gp"] >= MIN_GAMES]

    with _get_conn() as conn:
        for _, row in df.iterrows():
            conn.execute(
                f"""INSERT OR IGNORE INTO advanced_stats
                        ({','.join(keep)})
                    VALUES ({','.join(['?'] * len(keep))})""",
                tuple(row.get(c) for c in keep),
            )
        conn.commit()

    logger.info(f"  Wrote {len(df)} rows for {season}.")
    return len(df)


# ─────────────────────────────────────────────
# ORCHESTRATOR
# ─────────────────────────────────────────────

def fetch_all_stats(seasons: Optional[list[str]] = None) -> dict:
    """
    Pull traditional and advanced stats for all configured seasons.

    Args:
        seasons: List of season strings. Defaults to config.SEASONS.

    Returns:
        Dict with 'traditional' and 'advanced' row counts per season.
    """
    seasons = seasons or SEASONS
    results: dict = {"traditional": {}, "advanced": {}}

    logger.info(f"Fetching stats for seasons: {seasons}")
    for season in seasons:
        results["traditional"][season] = fetch_traditional_stats(season)
        results["advanced"][season]    = fetch_advanced_stats(season)

    total_trad = sum(results["traditional"].values())
    total_adv  = sum(results["advanced"].values())
    logger.info(
        f"Done. Traditional: {total_trad} rows, Advanced: {total_adv} rows."
    )
    return results


# ─────────────────────────────────────────────
# MAIN — run standalone
# ─────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )
    results = fetch_all_stats()
    print("\n── Stats fetch complete ──")
    for measure, seasons in results.items():
        for season, count in seasons.items():
            print(f"  {measure:<15} {season}  {count} rows")
    print()
