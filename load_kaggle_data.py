"""
load_kaggle_data.py

Loads NBA stats from Kaggle Basketball Reference CSV files into SQLite.
Run this instead of run_pipeline.py.

Setup:
1. Create a folder called kaggle_data/ in your project root
2. Extract the downloaded archive.zip into it
3. Run: python load_kaggle_data.py
4. Then run: python run_pipeline.py --ml-only
"""

import sqlite3
import logging
import numpy as np
import pandas as pd
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

ROOT       = Path(__file__).parent
DB_PATH    = ROOT / "database" / "nba.db"
KAGGLE_DIR = ROOT / "kaggle_data"

SEASONS    = [2024, 2025, 2026]
SEASON_MAP = {2024: "2023-24", 2025: "2024-25", 2026: "2025-26"}
MIN_GAMES  = 20
MIN_MPG    = 15.0


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = OFF")
    return conn


def clear_tables():
    logger.info("Clearing existing data...")
    with get_conn() as conn:
        for t in ["player_archetypes", "archetypes", "feature_matrix",
                  "shot_logs", "advanced_stats", "traditional_stats",
                  "players", "teams"]:
            conn.execute(f"DELETE FROM {t}")
        conn.commit()


def load_csvs():
    logger.info("Loading CSV files from kaggle_data/...")
    pg   = pd.read_csv(KAGGLE_DIR / "Player Per Game.csv")
    adv  = pd.read_csv(KAGGLE_DIR / "Advanced.csv")
    p100 = pd.read_csv(KAGGLE_DIR / "Per 100 Poss.csv")

    pg   = pg[(pg["season"].isin(SEASONS)) & (pg["lg"] == "NBA")].copy()
    adv  = adv[(adv["season"].isin(SEASONS)) & (adv["lg"] == "NBA")].copy()
    p100 = p100[(p100["season"].isin(SEASONS)) & (p100["lg"] == "NBA")].copy()

    def keep_best(df):
        return (df.sort_values("g", ascending=False)
                  .drop_duplicates(subset=["player_id", "season"], keep="first"))

    pg = keep_best(pg); adv = keep_best(adv); p100 = keep_best(p100)

    adv_cols = ["player_id", "season", "ts_percent", "usg_percent",
                "ast_percent", "orb_percent", "drb_percent",
                "trb_percent", "bpm"]
    merged = pg.merge(adv[adv_cols], on=["player_id", "season"], how="left"
             ).merge(p100[["player_id", "season", "o_rtg", "d_rtg"]],
                     on=["player_id", "season"], how="left")

    merged = merged[(merged["g"] >= MIN_GAMES) & (merged["mp_per_game"] >= MIN_MPG)]

    # create integer player_id (schema requires INTEGER PRIMARY KEY)
    unique_pids = merged["player_id"].unique()
    id_map = {pid: i + 1 for i, pid in enumerate(sorted(unique_pids))}
    merged["player_id_int"] = merged["player_id"].map(id_map)
    merged["season_str"]    = merged["season"].map(SEASON_MAP)

    logger.info(f"  {len(merged)} player-seasons, {len(unique_pids)} unique players.")
    return merged


def load_players(merged):
    logger.info("Writing players...")
    players = (merged[["player_id_int", "player", "pos", "team"]]
               .drop_duplicates("player_id_int").copy())

    with get_conn() as conn:
        for _, row in players.iterrows():
            parts = str(row["player"]).split()
            conn.execute("""
                INSERT OR IGNORE INTO players
                    (player_id, full_name, first_name, last_name,
                     is_active, team_abbr, position)
                VALUES (?, ?, ?, ?, 1, ?, ?)
            """, (int(row["player_id_int"]), row["player"],
                  parts[0], parts[-1],
                  str(row["team"]), str(row["pos"])))
        conn.commit()
    logger.info(f"  {len(players)} players written.")


def load_teams(merged):
    logger.info("Writing teams...")
    teams = (merged[merged["team"].str.len() == 3]["team"]
             .drop_duplicates().reset_index(drop=True))

    with get_conn() as conn:
        for i, abbr in enumerate(teams):
            conn.execute("""
                INSERT OR IGNORE INTO teams (team_id, full_name, abbreviation)
                VALUES (?, ?, ?)
            """, (i + 1, abbr, abbr))
        conn.commit()
    logger.info(f"  {len(teams)} teams written.")


def load_traditional_stats(merged):
    logger.info("Writing traditional_stats...")
    with get_conn() as conn:
        for _, row in merged.iterrows():
            conn.execute("""
                INSERT OR IGNORE INTO traditional_stats
                    (player_id, season, team_id, team_abbr, gp, min,
                     pts, reb, ast, stl, blk, tov,
                     fgm, fga, fg_pct, fg3m, fg3a, fg3_pct,
                     ftm, fta, ft_pct, oreb, dreb, plus_minus)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                int(row["player_id_int"]), row["season_str"],
                None, str(row["team"]), int(row["g"]),
                float(row.get("mp_per_game") or 0),
                float(row.get("pts_per_game") or 0),
                float(row.get("trb_per_game") or 0),
                float(row.get("ast_per_game") or 0),
                float(row.get("stl_per_game") or 0),
                float(row.get("blk_per_game") or 0),
                float(row.get("tov_per_game") or 0),
                float(row.get("fg_per_game") or 0),
                float(row.get("fga_per_game") or 0),
                float(row.get("fg_percent") or 0),
                float(row.get("x3p_per_game") or 0),
                float(row.get("x3pa_per_game") or 0),
                float(row.get("x3p_percent") or 0),
                float(row.get("ft_per_game") or 0),
                float(row.get("fta_per_game") or 0),
                float(row.get("ft_percent") or 0),
                float(row.get("orb_per_game") or 0),
                float(row.get("drb_per_game") or 0),
                0.0,
            ))
        conn.commit()
    logger.info(f"  {len(merged)} rows written.")


def load_advanced_stats(merged):
    logger.info("Writing advanced_stats...")
    df = merged.copy()
    df["ast_to"] = df["ast_per_game"] / (df["tov_per_game"].replace(0, 0.1))
    df["to_r"]   = df["tov_per_game"] / (df["mp_per_game"] / 36 + 0.001)
    bpm_min = df["bpm"].min(); bpm_max = df["bpm"].max()
    df["pie"] = (df["bpm"] - bpm_min) / (bpm_max - bpm_min + 0.001)

    with get_conn() as conn:
        for _, row in df.iterrows():
            conn.execute("""
                INSERT OR IGNORE INTO advanced_stats
                    (player_id, season, gp, min,
                     off_rating, def_rating, net_rating,
                     ast_pct, ast_to_ratio, oreb_pct, dreb_pct, reb_pct,
                     to_ratio, efg_pct, ts_pct, usg_pct, pace, pie)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                int(row["player_id_int"]), row["season_str"],
                int(row["g"]), float(row["mp_per_game"]),
                float(row.get("o_rtg") or 110),
                float(row.get("d_rtg") or 110),
                float(row.get("bpm") or 0),
                float(row.get("ast_percent") or 0),
                float(row.get("ast_to") or 0),
                float(row.get("orb_percent") or 0),
                float(row.get("drb_percent") or 0),
                float(row.get("trb_percent") or 0),
                float(row.get("to_r") or 0),
                float(row.get("e_fg_percent") or 0),
                float(row.get("ts_percent") or 0),
                float(row.get("usg_percent") or 0),
                100.0,
                float(row.get("pie") or 0),
            ))
        conn.commit()
    logger.info(f"  {len(df)} rows written.")


def print_summary():
    with get_conn() as conn:
        for table in ["players", "teams", "traditional_stats", "advanced_stats"]:
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            logger.info(f"  {table:<25} {count} rows")


if __name__ == "__main__":
    logger.info("NBA Player DNA - Kaggle Data Loader")

    if not KAGGLE_DIR.exists():
        logger.error("kaggle_data/ folder not found. Create it and put the CSV files in it.")
        raise SystemExit(1)

    for f in ["Player Per Game.csv", "Advanced.csv", "Per 100 Poss.csv"]:
        if not (KAGGLE_DIR / f).exists():
            logger.error(f"Missing file: {f}")
            raise SystemExit(1)

    clear_tables()
    merged = load_csvs()
    load_players(merged)
    load_teams(merged)
    load_traditional_stats(merged)
    load_advanced_stats(merged)

    logger.info("Summary:")
    print_summary()
    logger.info("Done! Now run the ML pipeline:")
    logger.info("  python run_pipeline.py --ml-only")
