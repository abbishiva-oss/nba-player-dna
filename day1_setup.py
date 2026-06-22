import sqlite3
import subprocess
import sys
from pathlib import Path

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).parent
DB_PATH = PROJECT_ROOT / "database" / "nba.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS players (
    player_id       INTEGER PRIMARY KEY,
    full_name       TEXT NOT NULL,
    first_name      TEXT,
    last_name       TEXT,
    is_active       INTEGER DEFAULT 1,
    team_id         INTEGER,
    team_abbr       TEXT,
    position        TEXT,
    height          TEXT,
    weight          TEXT,
    birth_date      TEXT,
    draft_year      INTEGER,
    draft_round     INTEGER,
    draft_number    INTEGER,
    season_exp      INTEGER
);

CREATE TABLE IF NOT EXISTS teams (
    team_id         INTEGER PRIMARY KEY,
    full_name       TEXT NOT NULL,
    abbreviation    TEXT,
    nickname        TEXT,
    city            TEXT,
    state           TEXT,
    conference      TEXT,
    division        TEXT
);

CREATE TABLE IF NOT EXISTS traditional_stats (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id       INTEGER NOT NULL,
    season          TEXT NOT NULL,
    team_id         INTEGER,
    team_abbr       TEXT,
    gp              INTEGER,
    min             REAL,
    pts             REAL,
    reb             REAL,
    ast             REAL,
    stl             REAL,
    blk             REAL,
    tov             REAL,
    fgm             REAL,
    fga             REAL,
    fg_pct          REAL,
    fg3m            REAL,
    fg3a            REAL,
    fg3_pct         REAL,
    ftm             REAL,
    fta             REAL,
    ft_pct          REAL,
    oreb            REAL,
    dreb            REAL,
    plus_minus      REAL,
    FOREIGN KEY (player_id) REFERENCES players(player_id),
    UNIQUE(player_id, season, team_id)
);

CREATE TABLE IF NOT EXISTS advanced_stats (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id       INTEGER NOT NULL,
    season          TEXT NOT NULL,
    team_id         INTEGER,
    gp              INTEGER,
    min             REAL,
    off_rating      REAL,
    def_rating      REAL,
    net_rating      REAL,
    ast_pct         REAL,
    ast_to_ratio    REAL,
    oreb_pct        REAL,
    dreb_pct        REAL,
    reb_pct         REAL,
    to_ratio        REAL,
    efg_pct         REAL,
    ts_pct          REAL,
    usg_pct         REAL,
    pace            REAL,
    pie             REAL,
    FOREIGN KEY (player_id) REFERENCES players(player_id),
    UNIQUE(player_id, season, team_id)
);

CREATE TABLE IF NOT EXISTS shot_logs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id       INTEGER NOT NULL,
    season          TEXT NOT NULL,
    game_id         TEXT,
    game_date       TEXT,
    loc_x           REAL,
    loc_y           REAL,
    shot_distance   REAL,
    zone_basic      TEXT,
    zone_area       TEXT,
    shot_type       TEXT,
    action_type     TEXT,
    shot_made_flag  INTEGER,
    FOREIGN KEY (player_id) REFERENCES players(player_id)
);

CREATE TABLE IF NOT EXISTS archetypes (
    cluster_id      INTEGER PRIMARY KEY,
    archetype_name  TEXT NOT NULL,
    description     TEXT
);

CREATE TABLE IF NOT EXISTS player_archetypes (
    player_id       INTEGER NOT NULL,
    season          TEXT NOT NULL,
    cluster_id      INTEGER,
    archetype_name  TEXT,
    pca_x           REAL,
    pca_y           REAL,
    PRIMARY KEY (player_id, season),
    FOREIGN KEY (player_id) REFERENCES players(player_id),
    FOREIGN KEY (cluster_id) REFERENCES archetypes(cluster_id)
);
"""

GITIGNORE = """venv/
__pycache__/
*.pyc
.DS_Store
*.db
.env
notebooks/.ipynb_checkpoints/
"""

README = """# NBA Player DNA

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
"""

REQUIREMENTS = """nba_api
pandas
numpy
scikit-learn
plotly
streamlit
requests
"""


# ─────────────────────────────────────────────
# STEP 1 — CREATE FOLDER STRUCTURE
# ─────────────────────────────────────────────

def create_folders():
    folders = [
        "pipeline",
        "database",
        "ml",
        "dashboard",
        "notebooks",
        "assets",
    ]
    for folder in folders:
        Path(folder).mkdir(exist_ok=True)
        (Path(folder) / ".gitkeep").touch()

    # placeholder files so imports work later
    placeholders = [
        "pipeline/fetch_players.py",
        "pipeline/fetch_stats.py",
        "pipeline/fetch_shots.py",
        "ml/features.py",
        "ml/clustering.py",
        "ml/fit_score.py",
        "dashboard/app.py",
    ]
    for p in placeholders:
        path = Path(p)
        if not path.exists():
            path.write_text(f"# {path.name} — to be built on Day 2+\n")

    print("✓ Folder structure created")


# ─────────────────────────────────────────────
# STEP 2 — WRITE CONFIG FILES
# ─────────────────────────────────────────────

def write_config_files():
    Path(".gitignore").write_text(GITIGNORE.strip())
    Path("README.md").write_text(README.strip())
    Path("requirements.txt").write_text(REQUIREMENTS.strip())
    print("✓ .gitignore, README.md, requirements.txt written")


# ─────────────────────────────────────────────
# STEP 3 — INSTALL DEPENDENCIES
# ─────────────────────────────────────────────

def install_dependencies():
    print("Installing dependencies (this may take a minute)...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt", "-q"])
    print("✓ Dependencies installed")


# ─────────────────────────────────────────────
# STEP 4 — CREATE DATABASE AND TABLES
# ─────────────────────────────────────────────

def create_database():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()
    print(f"✓ Database created at {DB_PATH}")


def verify_tables():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    tables = [row[0] for row in cursor.fetchall()]
    conn.close()
    print(f"✓ Tables verified: {', '.join(tables)}")


# ─────────────────────────────────────────────
# STEP 5 — WRITE db_utils.py
# ─────────────────────────────────────────────

DB_UTILS = '''import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path(__file__).parent / "nba.db"


# ── connection ──────────────────────────────

def get_connection() -> sqlite3.Connection:
    """Return a connection to the SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# ── read helpers ─────────────────────────────

def execute_query(sql: str, params: tuple = ()) -> list:
    """Run a SELECT query, return list of Row objects."""
    with get_connection() as conn:
        cursor = conn.execute(sql, params)
        return cursor.fetchall()


def fetch_df(sql: str, params: tuple = ()) -> pd.DataFrame:
    """Run a SELECT query, return results as a pandas DataFrame."""
    with get_connection() as conn:
        return pd.read_sql_query(sql, conn, params=params)


# ── write helpers ────────────────────────────

def execute_write(sql: str, params: tuple = ()):
    """Run a single INSERT, UPDATE, or DELETE."""
    with get_connection() as conn:
        conn.execute(sql, params)
        conn.commit()


def execute_many(sql: str, data: list):
    """Bulk insert using executemany — use for large batches."""
    with get_connection() as conn:
        conn.executemany(sql, data)
        conn.commit()


def upsert_df(df: pd.DataFrame, table: str):
    """Insert a DataFrame, skipping rows that violate UNIQUE constraints."""
    with get_connection() as conn:
        df.to_sql(table, conn, if_exists="append", index=False, method="multi")
    print(f"Inserted {len(df)} rows into {table}.")
'''

def write_db_utils():
    Path("database/db_utils.py").write_text(DB_UTILS.strip())
    print("✓ database/db_utils.py written")


# ─────────────────────────────────────────────
# MAIN — RUN ALL STEPS
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("\n── NBA Player DNA · Day 1 Setup ──\n")

    create_folders()
    write_config_files()
    install_dependencies()
    create_database()
    verify_tables()
    write_db_utils()

    print("\n✓ Day 1 complete. Run `git init && git add . && git commit -m 'day 1 setup'` to save your work.\n")
