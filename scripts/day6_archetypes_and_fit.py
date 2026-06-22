import sqlite3
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

DB_PATH = Path(__file__).parent / "database" / "nba.db"
ML_DIR  = Path(__file__).parent / "ml"

# ─────────────────────────────────────────────
# ARCHETYPE NAMES
# ─────────────────────────────────────────────
#
# After running Day 5, open ml/centroids.csv and look at each cluster's
# centroid stats. The script will also auto-suggest names based on the
# centroid values — but YOU should verify these make basketball sense.
#
# HOW TO NAME ARCHETYPES:
#   Look at each cluster's centroid and ask:
#     - High fg3a_per36 + low ast_pct          → perimeter scorer / shooter
#     - High ast_pct + moderate everything else → playmaker / initiator
#     - High blk_per36 + high dreb_pct          → rim anchor / defensive big
#     - High oreb_pct + low fg3a_per36          → physical/energy big
#     - Moderate fg3a + high def_rating         → 3-and-D wing
#     - High pts + high usg_pct                 → isolation scorer
#
# UPDATE THE DICT BELOW after reviewing your centroids.
# Keys are cluster IDs (integers), values are the archetype names.
# These will be written to the archetypes and player_archetypes tables.
#
# The auto-suggest function below will print suggested names for you —
# you can use those directly or edit them before the script writes to DB.
#
# ─── EDIT THIS DICT with your actual cluster IDs and names ───────────
ARCHETYPE_NAMES = {
    # these are placeholders — the auto-suggest will print better ones
    # after analyzing your real centroids. update before running.
    # example:
    # 0: "3-and-D Wing",
    # 1: "Playmaking Initiator",
    # 2: "Rim Anchor",
    # 3: "Isolation Scorer",
    # 4: "Stretch Big",
    # 5: "Energy Big",
    # 6: "Pass-First Guard",
    # 7: "Two-Way Wing",
}

# fit score weights — must sum to 1.0
# archetype_gap: how much this archetype is needed on the roster
# pie:           player impact estimate — overall quality bonus
# pts / ast:     extra nudge toward high-output players in needed roles
FIT_WEIGHTS = {
    "archetype_gap": 0.55,
    "pie":           0.25,
    "pts":           0.10,
    "ast":           0.10,
}


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def load_centroids() -> pd.DataFrame:
    path = ML_DIR / "centroids.csv"
    if not path.exists():
        raise FileNotFoundError("ml/centroids.csv not found — run Day 5 first")
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(int)
    return df


# ─────────────────────────────────────────────
# STEP 1 — AUTO-SUGGEST ARCHETYPE NAMES
# reads centroids.csv and suggests a name for each cluster
# based on which stats are highest relative to the others
# prints a table so you can verify before updating ARCHETYPE_NAMES above
# ─────────────────────────────────────────────

def auto_suggest_names(centroids: pd.DataFrame) -> dict:
    print("\n── Step 1: Auto-suggesting archetype names ──")
    print("  (Review these and update ARCHETYPE_NAMES at the top of the script)\n")

    suggestions = {}

    for cluster_id, row in centroids.iterrows():
        fg3a    = row.get("fg3a_per36", 0)
        ast_pct = row.get("ast_pct", 0)
        blk     = row.get("blk_per36", 0)
        oreb    = row.get("oreb_pct", 0)
        dreb    = row.get("dreb_pct", 0)
        pts     = row.get("pts", 0)
        usg     = row.get("usg_pct", 0)
        def_r   = row.get("def_rating", 110)
        ts      = row.get("ts_pct", 0.55)

        if fg3a > 7 and ast_pct < 22:
            name = "Perimeter Scorer"
        elif fg3a > 4 and def_r < 108 and ast_pct < 22:
            name = "3-and-D Wing"
        elif ast_pct > 30:
            name = "Playmaking Initiator"
        elif ast_pct > 20 and fg3a > 3:
            name = "Pass-First Guard"
        elif blk > 1.5 and dreb > 28:
            name = "Rim Anchor"
        elif oreb > 10 and fg3a < 2:
            name = "Energy / Physical Big"
        elif blk > 1.0 and fg3a > 2:
            name = "Stretch Big"
        elif pts > 22 and usg > 28:
            name = "Isolation Scorer"
        elif def_r < 107 and fg3a > 3:
            name = "Two-Way Wing"
        else:
            name = f"Cluster {cluster_id} (review manually)"

        suggestions[int(cluster_id)] = name

        print(f"  Cluster {cluster_id} → suggested: '{name}'")
        print(f"    pts={pts:.1f}  fg3a/36={fg3a:.1f}  ast%={ast_pct:.1f}  "
              f"oreb%={oreb:.1f}  dreb%={dreb:.1f}  blk/36={blk:.2f}  "
              f"ts%={ts:.3f}  usg%={usg:.1f}")
        print()

    return suggestions


# ─────────────────────────────────────────────
# STEP 2 — WRITE ARCHETYPE NAMES TO DB
# updates archetypes and player_archetypes tables
# uses ARCHETYPE_NAMES dict if populated, otherwise falls back to suggestions
# ─────────────────────────────────────────────

def write_archetype_names(name_map: dict):
    print("── Step 2: Writing archetype names to DB ──")

    with get_conn() as conn:
        for cluster_id, name in name_map.items():
            # update archetypes table
            conn.execute(
                "UPDATE archetypes SET archetype_name = ? WHERE cluster_id = ?",
                (name, cluster_id)
            )
            # update player_archetypes table
            conn.execute(
                "UPDATE player_archetypes SET archetype_name = ? WHERE cluster_id = ?",
                (name, cluster_id)
            )
        conn.commit()

        # verify
        rows = conn.execute(
            "SELECT cluster_id, archetype_name FROM archetypes ORDER BY cluster_id"
        ).fetchall()

    print("\n  Archetype table:")
    for cluster_id, name in rows:
        count = get_conn().execute(
            "SELECT COUNT(*) FROM player_archetypes WHERE cluster_id = ?",
            (cluster_id,)
        ).fetchone()[0]
        print(f"    Cluster {cluster_id}: {name:<30} ({count} player-seasons)")


# ─────────────────────────────────────────────
# STEP 3 — SHOW ARCHETYPE ROSTERS
# print sample players per archetype so you can
# verify the names match the actual player types
# ─────────────────────────────────────────────

def show_archetype_rosters():
    print("\n── Step 3: Archetype rosters (top players by PIE) ──")

    with get_conn() as conn:
        df = pd.read_sql_query("""
            SELECT
                pa.cluster_id,
                pa.archetype_name,
                p.full_name,
                t.pts, t.reb, t.ast, t.fg3a, t.blk,
                a.ts_pct, a.usg_pct, a.pie
            FROM player_archetypes pa
            JOIN players p           ON p.player_id = pa.player_id
            JOIN traditional_stats t ON t.player_id = pa.player_id
                                     AND t.season   = pa.season
            JOIN advanced_stats a    ON a.player_id = pa.player_id
                                     AND a.season   = pa.season
            ORDER BY pa.cluster_id, a.pie DESC
        """, conn)

    for cluster_id in sorted(df["cluster_id"].unique()):
        group = df[df["cluster_id"] == cluster_id]
        archetype = group.iloc[0]["archetype_name"]
        print(f"\n  [{cluster_id}] {archetype}  ({len(group)} player-seasons)")
        print(f"  {'Name':<22} {'PTS':>5} {'REB':>5} {'AST':>5} {'3PA':>5} {'BLK':>5} {'TS%':>6} {'PIE':>6}")
        print("  " + "-" * 62)
        for _, row in group.head(8).iterrows():
            print(
                f"  {row['full_name']:<22} "
                f"{row['pts']:>5.1f} {row['reb']:>5.1f} {row['ast']:>5.1f} "
                f"{row['fg3a']:>5.1f} {row['blk']:>5.1f} "
                f"{row['ts_pct']:>6.3f} {row['pie']:>6.3f}"
            )


# ─────────────────────────────────────────────
# STEP 4 — TEAM FIT SCORING ALGORITHM
#
# How fit score works:
#   1. Get a team's current roster archetype distribution
#   2. Compare to an ideal balanced distribution
#   3. Identify which archetypes have the biggest gap (underrepresented)
#   4. Score every available player by:
#        - how much their archetype fills the gap (55% weight)
#        - their overall PIE (25% weight)
#        - their scoring volume / playmaking (10% + 10%)
#   5. Return ranked list of top fits
#
# This mirrors what real front offices do — find the "missing piece"
# in a roster's archetype composition, then rank available players
# who fill that role by quality.
# ─────────────────────────────────────────────

def compute_team_fit(team_id: int, top_n: int = 10) -> pd.DataFrame:
    with get_conn() as conn:
        # get team name
        team_row = conn.execute(
            "SELECT full_name, abbreviation FROM teams WHERE team_id = ?", (team_id,)
        ).fetchone()
        team_name = team_row[0] if team_row else f"Team {team_id}"

        # get all archetype names in DB (these are our universe)
        all_archetypes = [
            r[0] for r in conn.execute(
                "SELECT archetype_name FROM archetypes ORDER BY cluster_id"
            ).fetchall()
        ]

        # get the team's current roster — most recent season per player
        roster = pd.read_sql_query(f"""
            SELECT
                pa.player_id, p.full_name,
                pa.archetype_name, pa.cluster_id,
                t.season, t.gp, t.min,
                t.pts, t.reb, t.ast,
                a.pie, a.usg_pct, a.ts_pct
            FROM player_archetypes pa
            JOIN players p           ON p.player_id = pa.player_id
            JOIN traditional_stats t ON t.player_id = pa.player_id
                                     AND t.season   = pa.season
            JOIN advanced_stats a    ON a.player_id = pa.player_id
                                     AND a.season   = pa.season
            WHERE t.team_id = {team_id}
            ORDER BY t.season DESC, a.pie DESC
        """, conn)

        # get all available players NOT on this team (latest season)
        available = pd.read_sql_query(f"""
            SELECT
                pa.player_id, p.full_name,
                pa.archetype_name, pa.cluster_id,
                t.season, t.gp, t.min,
                t.pts, t.reb, t.ast,
                a.pie, a.usg_pct, a.ts_pct
            FROM player_archetypes pa
            JOIN players p           ON p.player_id = pa.player_id
            JOIN traditional_stats t ON t.player_id = pa.player_id
                                     AND t.season   = pa.season
            JOIN advanced_stats a    ON a.player_id = pa.player_id
                                     AND a.season   = pa.season
            WHERE t.team_id != {team_id}
              AND t.min >= 15.0
              AND t.gp  >= 20
        """, conn)

    if roster.empty:
        print(f"  No roster data found for team_id={team_id}")
        return pd.DataFrame()

    # ── compute archetype distribution gap ──────────────────────────
    n_players     = max(len(roster), 1)
    ideal_pct     = 1.0 / len(all_archetypes)
    archetype_cts = Counter(roster["archetype_name"].tolist())
    actual_pct    = {a: archetype_cts.get(a, 0) / n_players for a in all_archetypes}

    # gap = how much we're below the ideal for each archetype
    # clamp at 0 — negative gap (overrepresented) doesn't penalize players
    gap = {a: max(ideal_pct - actual_pct.get(a, 0), 0) for a in all_archetypes}

    # ── score available players ─────────────────────────────────────
    if available.empty:
        return pd.DataFrame()

    df = available.copy()

    # how much their archetype fills the gap
    df["archetype_gap"] = df["archetype_name"].map(lambda x: gap.get(x, 0))

    # normalize each component to [0, 1] across available players
    def norm(series: pd.Series) -> pd.Series:
        rng = series.max() - series.min()
        return (series - series.min()) / (rng if rng > 0 else 1e-9)

    df["gap_norm"] = norm(df["archetype_gap"])
    df["pie_norm"] = norm(df["pie"].fillna(0))
    df["pts_norm"] = norm(df["pts"].fillna(0))
    df["ast_norm"] = norm(df["ast"].fillna(0))

    # weighted fit score → scale to 0–100
    df["fit_score"] = (
        FIT_WEIGHTS["archetype_gap"] * df["gap_norm"] +
        FIT_WEIGHTS["pie"]           * df["pie_norm"] +
        FIT_WEIGHTS["pts"]           * df["pts_norm"] +
        FIT_WEIGHTS["ast"]           * df["ast_norm"]
    ) * 100

    df["fit_score"] = df["fit_score"].round(1)

    # sort by fit score, deduplicate to one row per player (best season)
    df = (
        df.sort_values("fit_score", ascending=False)
          .drop_duplicates(subset=["player_id"])
          .head(top_n)
          .reset_index(drop=True)
    )

    return team_name, roster, gap, df


# ─────────────────────────────────────────────
# STEP 5 — PRINT FIT REPORT
# formatted output for a given team
# ─────────────────────────────────────────────

def print_fit_report(team_id: int):
    result = compute_team_fit(team_id, top_n=10)
    if isinstance(result, pd.DataFrame):
        return  # empty

    team_name, roster, gap, ranked = result

    print(f"\n  ── {team_name} Roster Fit Analysis ──")

    print(f"\n  Current roster ({len(roster)} players):")
    for _, row in roster.iterrows():
        print(f"    {row['full_name']:<22} {row['archetype_name']}")

    print("\n  Archetype gap (positive = underrepresented):")
    for archetype, g in sorted(gap.items(), key=lambda x: -x[1]):
        bar = "█" * int(g * 30)
        print(f"    {archetype:<30} {g:+.3f}  {bar}")

    print(f"\n  Top {len(ranked)} free agent fits:")
    print(f"  {'#':<3} {'Name':<22} {'Archetype':<25} {'Fit':>5} {'PTS':>5} {'AST':>5} {'REB':>5} {'TS%':>6}")
    print("  " + "-" * 78)
    for i, (_, row) in enumerate(ranked.iterrows(), 1):
        print(
            f"  {i:<3} {row['full_name']:<22} {row['archetype_name']:<25} "
            f"{row['fit_score']:>5.1f} {row['pts']:>5.1f} "
            f"{row['ast']:>5.1f} {row['reb']:>5.1f} {row['ts_pct']:>6.3f}"
        )


# ─────────────────────────────────────────────
# STEP 6 — SAVE FIT SCORING FUNCTION TO ML DIR
# write fit_score.py so the dashboard can import it directly
# ─────────────────────────────────────────────

FIT_SCORE_MODULE = '''"""
fit_score.py — Team Fit Scoring Module
Imported by dashboard/app.py to power the Team Fit Analyzer page.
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


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def get_all_teams() -> pd.DataFrame:
    """Return all teams as a DataFrame for dropdowns."""
    with get_conn() as conn:
        return pd.read_sql_query(
            "SELECT team_id, full_name, abbreviation FROM teams ORDER BY full_name",
            conn
        )


def get_all_archetypes() -> list:
    """Return list of archetype names."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT archetype_name FROM archetypes ORDER BY cluster_id"
        ).fetchall()
    return [r[0] for r in rows]


def get_team_roster(team_id: int) -> pd.DataFrame:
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
            WHERE t.team_id = {team_id}
            ORDER BY a.pie DESC
        """, conn)


def compute_fit(team_id: int, min_mpg: float = 15.0,
                min_gp: int = 20, top_n: int = 15) -> dict:
    """
    Main fit scoring function called by the dashboard.

    Returns a dict with:
        team_name    : str
        roster       : DataFrame — current roster with archetypes
        gap          : dict — archetype gap values
        ranked       : DataFrame — top N fit candidates ranked by fit_score
    """
    with get_conn() as conn:
        team_row = conn.execute(
            "SELECT full_name FROM teams WHERE team_id = ?", (team_id,)
        ).fetchone()
        team_name = team_row[0] if team_row else f"Team {team_id}"

        all_archetypes = [
            r[0] for r in conn.execute(
                "SELECT archetype_name FROM archetypes ORDER BY cluster_id"
            ).fetchall()
        ]

        roster = pd.read_sql_query(f"""
            SELECT pa.player_id, p.full_name, pa.archetype_name, pa.cluster_id,
                   t.pts, t.reb, t.ast, t.season, a.pie, a.usg_pct, a.ts_pct
            FROM player_archetypes pa
            JOIN players p           ON p.player_id = pa.player_id
            JOIN traditional_stats t ON t.player_id = pa.player_id
                                     AND t.season   = pa.season
            JOIN advanced_stats a    ON a.player_id = pa.player_id
                                     AND a.season   = pa.season
            WHERE t.team_id = {team_id}
            ORDER BY a.pie DESC
        """, conn)

        available = pd.read_sql_query(f"""
            SELECT pa.player_id, p.full_name, pa.archetype_name, pa.cluster_id,
                   t.pts, t.reb, t.ast, t.season, a.pie, a.usg_pct, a.ts_pct
            FROM player_archetypes pa
            JOIN players p           ON p.player_id = pa.player_id
            JOIN traditional_stats t ON t.player_id = pa.player_id
                                     AND t.season   = pa.season
            JOIN advanced_stats a    ON a.player_id = pa.player_id
                                     AND a.season   = pa.season
            WHERE t.team_id != {team_id}
              AND t.min >= {min_mpg}
              AND t.gp  >= {min_gp}
        """, conn)

    if roster.empty or available.empty:
        return {"team_name": team_name, "roster": roster,
                "gap": {}, "ranked": pd.DataFrame()}

    n_players  = max(len(roster), 1)
    ideal_pct  = 1.0 / max(len(all_archetypes), 1)
    cts        = Counter(roster["archetype_name"].tolist())
    actual_pct = {a: cts.get(a, 0) / n_players for a in all_archetypes}
    gap        = {a: max(ideal_pct - actual_pct.get(a, 0), 0) for a in all_archetypes}

    df = available.copy()
    df["archetype_gap"] = df["archetype_name"].map(lambda x: gap.get(x, 0))

    def norm(s):
        rng = s.max() - s.min()
        return (s - s.min()) / (rng if rng > 0 else 1e-9)

    df["fit_score"] = (
        FIT_WEIGHTS["archetype_gap"] * norm(df["archetype_gap"]) +
        FIT_WEIGHTS["pie"]           * norm(df["pie"].fillna(0)) +
        FIT_WEIGHTS["pts"]           * norm(df["pts"].fillna(0)) +
        FIT_WEIGHTS["ast"]           * norm(df["ast"].fillna(0))
    ) * 100

    ranked = (
        df.sort_values("fit_score", ascending=False)
          .drop_duplicates(subset=["player_id"])
          .head(top_n)
          .reset_index(drop=True)
    )
    ranked["fit_score"] = ranked["fit_score"].round(1)

    return {
        "team_name": team_name,
        "roster":    roster,
        "gap":       gap,
        "ranked":    ranked,
    }
'''

def save_fit_score_module():
    path = ML_DIR / "fit_score.py"
    path.write_text(FIT_SCORE_MODULE.strip())
    print(f"\n── Step 6: fit_score.py saved to {path} ──")
    print("  The dashboard will import compute_fit() from this module.")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("\n── NBA Player DNA · Day 6: Archetype Labeling + Team Fit Scoring ──\n")

    # ── load centroids from Day 5 ──
    centroids = load_centroids()

    # ── auto-suggest names ──
    suggestions = auto_suggest_names(centroids)

    # ── decide which names to use ──
    # if ARCHETYPE_NAMES dict at top is populated, use that
    # otherwise fall back to the auto-suggestions
    if ARCHETYPE_NAMES:
        name_map = ARCHETYPE_NAMES
        print("  Using ARCHETYPE_NAMES from config (manually set).")
    else:
        name_map = suggestions
        print("  ARCHETYPE_NAMES not set — using auto-suggestions.")
        print("  To override: edit ARCHETYPE_NAMES at the top of this script and rerun.\n")

    # ── write names to DB ──
    write_archetype_names(name_map)

    # ── show rosters per archetype ──
    show_archetype_rosters()

    # ── test team fit on a few teams ──
    print("\n── Step 4 & 5: Team Fit Scoring ──")
    print("  Testing fit scoring on available teams...\n")

    with get_conn() as conn:
        team_ids = [
            r[0] for r in conn.execute(
                """SELECT DISTINCT t.team_id FROM traditional_stats t
                   JOIN teams tm ON tm.team_id = t.team_id
                   LIMIT 3"""
            ).fetchall()
        ]

    for team_id in team_ids:
        print_fit_report(team_id)
        print()

    # ── save fit_score module ──
    save_fit_score_module()

    print("\n✓ Day 6 complete.")
    print("\n  What was built:")
    print("    ✓ Archetype names written to archetypes + player_archetypes tables")
    print("    ✓ Team fit scoring algorithm validated on real teams")
    print("    ✓ ml/fit_score.py module ready for dashboard import")
    print("\n  ── Important: review archetype names ──")
    print("  Open ml/cluster_assignments.csv and check that well-known players")
    print("  are in archetypes that make basketball sense.")
    print("  If not, edit ARCHETYPE_NAMES at the top of this script and rerun.")
    print("\n  Commit: git add . && git commit -m 'day 6: archetype labeling + fit scoring'\n")
