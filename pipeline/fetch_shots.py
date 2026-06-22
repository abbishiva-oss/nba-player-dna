"""
pipeline/fetch_shots.py

Pulls shot chart data (x/y coordinates, zone, shot type, make/miss)
for every qualified player per season using the ShotChartDetail endpoint.
Shot charts are per-player — one API call per player per season.

Usage:
    from pipeline.fetch_shots import fetch_all_shots
    fetch_all_shots()
"""

import logging
import sqlite3
import time
from pathlib import Path
from typing import Optional

import pandas as pd
from nba_api.stats.endpoints import shotchartdetail

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    DB_PATH, SEASONS, API_HEADERS,
    API_SLEEP_SHOTS, MIN_GAMES, MIN_MPG,
)

logger = logging.getLogger(__name__)

_SHOT_COLS = {
    "PLAYER_ID":       "player_id",
    "GAME_ID":         "game_id",
    "GAME_DATE":       "game_date",
    "LOC_X":           "loc_x",
    "LOC_Y":           "loc_y",
    "SHOT_DISTANCE":   "shot_distance",
    "SHOT_ZONE_BASIC": "zone_basic",
    "SHOT_ZONE_AREA":  "zone_area",
    "SHOT_TYPE":       "shot_type",
    "ACTION_TYPE":     "action_type",
    "SHOT_MADE_FLAG":  "shot_made_flag",
}

_KEEP = [
    "player_id", "season", "game_id", "game_date",
    "loc_x", "loc_y", "shot_distance",
    "zone_basic", "zone_area", "shot_type",
    "action_type", "shot_made_flag",
]


# ─────────────────────────────────────────────
# DB HELPER
# ─────────────────────────────────────────────

def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# ─────────────────────────────────────────────
# GET QUALIFIED PLAYERS
# only pull shot charts for players above the minutes threshold
# avoids wasting API calls on end-of-bench players
# ─────────────────────────────────────────────

def get_qualified_players(season: str) -> list[tuple[int, int]]:
    """
    Return (player_id, team_id) tuples for players who played enough
    to be meaningful in clustering — filters by MIN_GAMES and MIN_MPG.

    Args:
        season: NBA season string, e.g. "2023-24".

    Returns:
        List of (player_id, team_id) tuples.
    """
    with _get_conn() as conn:
        df = pd.read_sql_query(
            f"""SELECT DISTINCT player_id, team_id
                FROM traditional_stats
                WHERE season = '{season}'
                  AND gp  >= {MIN_GAMES}
                  AND min >= {MIN_MPG}""",
            conn,
        )
    return list(zip(df["player_id"], df["team_id"]))


# ─────────────────────────────────────────────
# FETCH SHOTS FOR ONE SEASON
# ─────────────────────────────────────────────

def fetch_shot_logs(season: str,
                    player_ids: Optional[list[tuple[int, int]]] = None) -> int:
    """
    Pull shot chart data for all qualified players in a season.
    Prints progress every 25 players so you can monitor a long run.

    Args:
        season:     NBA season string, e.g. "2023-24".
        player_ids: Optional list of (player_id, team_id) tuples.
                    Defaults to all qualified players in the season.

    Returns:
        Total shot attempts written to the database.
    """
    player_ids = player_ids or get_qualified_players(season)
    logger.info(
        f"Fetching shot logs for {season} — {len(player_ids)} players..."
    )

    all_shots: list[pd.DataFrame] = []
    failed: list[int] = []

    for i, (player_id, team_id) in enumerate(player_ids):
        try:
            time.sleep(API_SLEEP_SHOTS)
            endpoint = shotchartdetail.ShotChartDetail(
                player_id=player_id,
                team_id=team_id,
                season_nullable=season,
                season_type_all_star="Regular Season",
                context_measure_simple="FGA",
                headers=API_HEADERS,
                timeout=60,
            )
            df = endpoint.get_data_frames()[0]
            if df.empty:
                continue

            df = df.rename(columns=_SHOT_COLS)
            df["season"] = season
            df = df[[c for c in _KEEP if c in df.columns]]
            all_shots.append(df)

            if (i + 1) % 25 == 0:
                logger.info(f"  {i + 1}/{len(player_ids)} players done...")

        except Exception as exc:
            logger.warning(f"  Failed player_id={player_id}: {exc}")
            failed.append(player_id)
            time.sleep(2)  # back off after a failure

    if not all_shots:
        logger.warning(f"No shot data returned for {season}.")
        return 0

    combined = pd.concat(all_shots, ignore_index=True)

    # clean: valid court coordinates only
    combined = combined[combined["loc_x"].between(-250, 250)]
    combined = combined[combined["loc_y"].between(-50, 470)]
    combined = combined[combined["shot_made_flag"].isin([0, 1])]
    combined = combined.dropna(subset=["zone_basic", "zone_area"])
    combined = combined.drop_duplicates(
        subset=["player_id", "game_id", "loc_x", "loc_y", "action_type"]
    )

    with _get_conn() as conn:
        combined.to_sql(
            "shot_logs", conn, if_exists="append", index=False, method="multi"
        )

    if failed:
        logger.warning(
            f"  {len(failed)} players failed and were skipped."
        )
    logger.info(
        f"  Wrote {len(combined)} shot attempts for {season}."
    )
    return len(combined)


# ─────────────────────────────────────────────
# ORCHESTRATOR
# ─────────────────────────────────────────────

def fetch_all_shots(seasons: Optional[list[str]] = None) -> dict[str, int]:
    """
    Pull shot logs for all configured seasons.

    Args:
        seasons: List of season strings. Defaults to config.SEASONS.

    Returns:
        Dict mapping season string to number of shot attempts written.
    """
    seasons = seasons or SEASONS
    results: dict[str, int] = {}

    logger.info(
        "Starting shot log fetch. This takes 15–30 min for 3 seasons."
    )
    for season in seasons:
        results[season] = fetch_shot_logs(season)

    total = sum(results.values())
    logger.info(f"Shot fetch complete. Total: {total:,} shot attempts.")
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
    results = fetch_all_shots()
    print("\n── Shot fetch complete ──")
    for season, count in results.items():
        print(f"  {season}  {count:,} shots")
    print()
