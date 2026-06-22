"""
pipeline/fetch_players.py

Pulls all active NBA players and all 30 teams from nba_api's
static data (no API call needed — bundled with the library)
and writes them to the SQLite database.

Usage:
    from pipeline.fetch_players import fetch_players, fetch_teams
    fetch_teams()
    fetch_players()
"""

import logging
import sqlite3
from pathlib import Path

import pandas as pd
from nba_api.stats.static import players, teams

# import config from project root
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DB_PATH

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# DB HELPER
# ─────────────────────────────────────────────

def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# ─────────────────────────────────────────────
# FETCH TEAMS
# ─────────────────────────────────────────────

def fetch_teams() -> int:
    """
    Load all 30 NBA teams from nba_api static data and write to the
    teams table. Uses INSERT OR IGNORE so reruns are safe.

    Returns:
        Number of teams written to the database.
    """
    logger.info("Loading teams from nba_api static data...")
    raw = teams.get_teams()
    df  = pd.DataFrame(raw)

    df = df.rename(columns={"id": "team_id"})
    df["conference"] = None
    df["division"]   = None

    keep = ["team_id", "full_name", "abbreviation", "nickname",
            "city", "state", "conference", "division"]
    df = df[[c for c in keep if c in df.columns]]

    with _get_conn() as conn:
        for _, row in df.iterrows():
            conn.execute(
                """INSERT OR IGNORE INTO teams
                       (team_id, full_name, abbreviation, nickname,
                        city, state, conference, division)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                tuple(row.get(c) for c in keep),
            )
        conn.commit()

    logger.info(f"Loaded {len(df)} teams.")
    return len(df)


# ─────────────────────────────────────────────
# FETCH PLAYERS
# ─────────────────────────────────────────────

def fetch_players() -> int:
    """
    Load all active NBA players from nba_api static data and write
    to the players table. The static endpoint returns player IDs,
    names, and active status — team/position info comes later from
    the stats endpoints.

    Returns:
        Number of players written to the database.
    """
    logger.info("Loading active players from nba_api static data...")
    raw = players.get_active_players()
    df  = pd.DataFrame(raw)
    df  = df.rename(columns={"id": "player_id"})

    # columns not available in static data — populated by fetch_stats
    for col in ["team_id", "team_abbr", "position", "height",
                "weight", "birth_date", "draft_year",
                "draft_round", "draft_number", "season_exp"]:
        df[col] = None

    with _get_conn() as conn:
        for _, row in df.iterrows():
            conn.execute(
                """INSERT OR IGNORE INTO players
                       (player_id, full_name, first_name, last_name, is_active,
                        team_id, team_abbr, position, height, weight, birth_date,
                        draft_year, draft_round, draft_number, season_exp)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    int(row["player_id"]), row["full_name"],
                    row["first_name"],    row["last_name"],
                    int(row["is_active"]),
                    None, None, None, None, None,
                    None, None, None, None, None,
                ),
            )
        conn.commit()

    logger.info(f"Loaded {len(df)} active players.")
    return len(df)


# ─────────────────────────────────────────────
# MAIN — run standalone
# ─────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )
    n_teams   = fetch_teams()
    n_players = fetch_players()
    print(f"\n✓ {n_teams} teams and {n_players} players loaded into database.\n")
