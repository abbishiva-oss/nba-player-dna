"""
config.py — Centralized configuration for NBA Player DNA.

All constants, thresholds, API settings, and feature definitions
live here. Import this module anywhere rather than hardcoding values.
"""

from pathlib import Path

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────

ROOT_DIR  = Path(__file__).parent
DB_PATH   = ROOT_DIR / "database" / "nba.db"
ML_DIR    = ROOT_DIR / "ml"
LOG_DIR   = ROOT_DIR / "logs"

LOG_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────
# DATA PIPELINE
# ─────────────────────────────────────────────

# seasons to pull — add more here if you want a larger dataset
SEASONS = ["2021-22", "2022-23", "2023-24"]

# minimum thresholds for including a player in clustering
MIN_GAMES   = 20    # minimum games played in a season
MIN_MPG     = 15.0  # minimum minutes per game

# nba_api rate limiting — sleep between requests to avoid 429s
API_SLEEP_STATS = 1.0   # seconds between league-wide stat pulls
API_SLEEP_SHOTS = 1.2   # seconds between per-player shot chart pulls

# nba_api requires these headers or returns HTTP 403
API_HEADERS = {
    "Host": "stats.nba.com",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
    "Referer": "https://stats.nba.com/",
    "Connection": "keep-alive",
}

# ─────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────

# the 15 features used for PCA + K-Means clustering
# chosen to cover all dimensions of player style
FEATURE_COLS: list[str] = [
    # scoring
    "pts",           # points per game
    "ts_pct",        # true shooting % — best single efficiency metric
    "fg3a_per36",    # 3-point attempt rate normalized per 36 minutes
    "fg3_pct",       # 3-point shooting accuracy
    # playmaking
    "ast_pct",       # % of teammate FGs assisted while on floor
    "ast_to_ratio",  # assist-to-turnover ratio
    # rebounding
    "oreb_pct",      # offensive rebounding %
    "dreb_pct",      # defensive rebounding %
    # usage & impact
    "usg_pct",       # usage rate
    "stl_per36",     # steals per 36 min (normalized for role fairness)
    "blk_per36",     # blocks per 36 min (normalized for role fairness)
    # ratings
    "def_rating",    # points allowed per 100 possessions on floor
    "off_rating",    # points scored per 100 possessions on floor
    "to_ratio",      # turnover ratio
    "pie",           # player impact estimate — nba's all-in-one metric
]

# outlier clipping bounds (percentile)
OUTLIER_LOW  = 0.01
OUTLIER_HIGH = 0.99

# ─────────────────────────────────────────────
# CLUSTERING
# ─────────────────────────────────────────────

K_MIN       = 2    # minimum K to evaluate
K_MAX       = 12   # maximum K to evaluate
KMEANS_INIT = 20   # number of random restarts per K

# ─────────────────────────────────────────────
# TEAM FIT SCORING
# ─────────────────────────────────────────────

# weights for the fit score — must sum to 1.0
FIT_WEIGHTS = {
    "archetype_gap": 0.55,  # how much the team needs this archetype
    "pie":           0.25,  # player quality bonus
    "pts":           0.10,  # scoring output
    "ast":           0.10,  # playmaking output
}

# default filter thresholds for fit candidates
FIT_MIN_MPG = 15.0
FIT_MIN_GP  = 20
FIT_TOP_N   = 15

# ─────────────────────────────────────────────
# DASHBOARD
# ─────────────────────────────────────────────

# consistent archetype color palette across all pages
# add more if K > 8
ARCHETYPE_COLORS = [
    "#3A86FF",  # blue
    "#E84855",  # red
    "#06D6A0",  # teal
    "#FFB703",  # amber
    "#8338EC",  # purple
    "#FB5607",  # orange
    "#2DC653",  # green
    "#FF006E",  # pink
]

# radar chart axes for player comparison page
RADAR_FEATURES = [
    ("pts",        "Scoring"),
    ("ts_pct",     "Efficiency"),
    ("ast_pct",    "Playmaking"),
    ("dreb_pct",   "Rebounding"),
    ("blk_per36",  "Rim Protection"),
    ("fg3a_per36", "3PT Volume"),
    ("usg_pct",    "Usage"),
    ("pie",        "Impact"),
]
