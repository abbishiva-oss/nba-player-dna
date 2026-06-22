"""
fit_score.py — Team Fit Scoring Module
Imported by dashboard/app.py to power the Team Fit Analyzer page.
Uses team_abbr instead of team_id since our Kaggle data doesn't have team IDs.
"""
import sqlite3
import pandas as pd
from pathlib import Path
from collections import Counter

DB_PATH = Path(__file__).parent.parent / "database" / "nba.db"

FIT_WEIGHTS = {
    "archetype_gap": 0.55,
    "pie":           0.25,
    "pts":           0.10,
    "ast":           0.10,
}

LATEST_SEASON = "2025-26"


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def get_all_teams() -> pd.DataFrame:
    """Return all teams as a DataFrame for dropdowns."""
    with get_conn() as conn:
        df = pd.read_sql_query(
            """SELECT DISTINCT team_abbr as abbreviation,
                      team_abbr as full_name,
                      team_abbr as team_id
               FROM traditional_stats
               WHERE team_abbr NOT IN ('2TM','3TM','TOT')
               ORDER BY team_abbr""",
            conn
        )
    return df


def get_all_archetypes() -> list:
    """Return list of archetype names."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT archetype_name FROM archetypes ORDER BY cluster_id"
        ).fetchall()
    return [r[0] for r in rows]


def get_team_roster(team_abbr: str) -> pd.DataFrame:
    """Return the current roster for a team with archetype labels."""
    with get_conn() as conn:
        return pd.read_sql_query(f"""
            SELECT pa.player_id, p.full_name, pa.archetype_name,
                   t.pts, t.reb, t.ast, t.season,
                   a.pie, a.usg_pct, a.ts_pct
            FROM player_archetypes pa
            JOIN players p           ON p.player_id = pa.player_id
            JOIN traditional_stats t ON t.player_id = pa.player_id
                                     AND t.season   = pa.season
            JOIN advanced_stats a    ON a.player_id = pa.player_id
                                     AND a.season   = pa.season
            WHERE t.team_abbr = '{team_abbr}'
              AND t.season = '{LATEST_SEASON}'
            ORDER BY a.pie DESC
        """, conn)


def compute_fit(team_id: str, min_mpg: float = 15.0,
                min_gp: int = 20, top_n: int = 15) -> dict:
    """
    Main fit scoring function called by the dashboard.
    team_id is actually team_abbr (e.g. 'BOS', 'LAL').

    Returns a dict with:
        team_name    : str
        roster       : DataFrame
        gap          : dict
        ranked       : DataFrame
    """
    team_abbr = str(team_id)
    team_name = team_abbr

    with get_conn() as conn:
        all_archetypes = [
            r[0] for r in conn.execute(
                "SELECT archetype_name FROM archetypes ORDER BY cluster_id"
            ).fetchall()
        ]

        # get roster for latest season
        roster = pd.read_sql_query(f"""
            SELECT pa.player_id, p.full_name, pa.archetype_name,
                   t.pts, t.reb, t.ast, t.min, t.gp, t.season,
                   a.pie, a.usg_pct, a.ts_pct
            FROM player_archetypes pa
            JOIN players p           ON p.player_id = pa.player_id
            JOIN traditional_stats t ON t.player_id = pa.player_id
                                     AND t.season   = pa.season
            JOIN advanced_stats a    ON a.player_id = pa.player_id
                                     AND a.season   = pa.season
            WHERE t.team_abbr = '{team_abbr}'
              AND t.season = '{LATEST_SEASON}'
              AND t.min >= {min_mpg}
              AND t.gp  >= {min_gp}
            ORDER BY a.pie DESC
        """, conn)

        if roster.empty:
            return {
                "team_name": team_name,
                "roster":    roster,
                "gap":       {a: 0.0 for a in all_archetypes},
                "ranked":    pd.DataFrame(),
            }

        # get available players (not on this team)
        roster_ids = roster["player_id"].tolist()
        placeholders = ",".join("?" * len(roster_ids))
        available = pd.read_sql_query(f"""
            SELECT pa.player_id, p.full_name, pa.archetype_name,
                   t.pts, t.reb, t.ast, t.min, t.gp, t.season,
                   a.pie, a.usg_pct, a.ts_pct
            FROM player_archetypes pa
            JOIN players p           ON p.player_id = pa.player_id
            JOIN traditional_stats t ON t.player_id = pa.player_id
                                     AND t.season   = pa.season
            JOIN advanced_stats a    ON a.player_id = pa.player_id
                                     AND a.season   = pa.season
            WHERE t.season = '{LATEST_SEASON}'
              AND t.min >= {min_mpg}
              AND t.gp  >= {min_gp}
              AND pa.player_id NOT IN ({placeholders})
            ORDER BY a.pie DESC
        """, conn, params=roster_ids)

    if available.empty:
        return {
            "team_name": team_name,
            "roster":    roster,
            "gap":       {a: 0.0 for a in all_archetypes},
            "ranked":    pd.DataFrame(),
        }

    # compute archetype gap
    n_players = max(len(roster), 1)
    cts = Counter(roster["archetype_name"].tolist())
    ideal_share = 1.0 / len(all_archetypes)
    gap = {}
    for arch in all_archetypes:
        actual_share = cts.get(arch, 0) / n_players
        gap[arch] = max(0.0, ideal_share - actual_share)

    # normalize gap to 0-1
    max_gap = max(gap.values()) if gap else 1.0
    if max_gap > 0:
        gap_norm = {k: v / max_gap for k, v in gap.items()}
    else:
        gap_norm = {k: 0.0 for k in gap}

    # normalize pie and stats
    def norm_col(series):
        mn, mx = series.min(), series.max()
        if mx - mn < 1e-9:
            return series * 0
        return (series - mn) / (mx - mn)

    available = available.copy()
    available["pie_norm"] = norm_col(available["pie"].fillna(0))
    available["pts_norm"] = norm_col(available["pts"].fillna(0))
    available["ast_norm"] = norm_col(available["ast"].fillna(0))
    available["gap_score"] = available["archetype_name"].map(gap_norm).fillna(0)

    # compute fit score
    w = FIT_WEIGHTS
    available["fit_score"] = (
        w["archetype_gap"] * available["gap_score"] +
        w["pie"]           * available["pie_norm"] +
        w["pts"]           * available["pts_norm"] +
        w["ast"]           * available["ast_norm"]
    ) * 100

    available["fit_score"] = available["fit_score"].clip(0, 100).round(1)

    ranked = (available
              .sort_values("fit_score", ascending=False)
              .drop_duplicates(subset=["player_id"])
              .head(top_n)
              .reset_index(drop=True))

    return {
        "team_name": team_name,
        "roster":    roster,
        "gap":       gap,
        "ranked":    ranked,
    }
