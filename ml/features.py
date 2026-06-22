"""
ml/features.py

Feature engineering module for NBA Player DNA.
Loads raw stats from the database, derives the 15 clustering features,
handles outliers, scales with StandardScaler, and writes the
feature_matrix table.

Usage:
    from ml.features import build_feature_matrix
    df, X_scaled, scaler = build_feature_matrix()
"""

import logging
import pickle
import sqlite3
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    DB_PATH, ML_DIR,
    FEATURE_COLS, MIN_GAMES, MIN_MPG,
    OUTLIER_LOW, OUTLIER_HIGH,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# DB HELPERS
# ─────────────────────────────────────────────

def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _create_feature_table():
    """Create the feature_matrix table (drops and recreates each run)."""
    with _get_conn() as conn:
        conn.execute("DROP TABLE IF EXISTS feature_matrix")
        cols_sql = ",\n".join(
            f"    {col:<16} REAL" for col in FEATURE_COLS
        )
        conn.execute(f"""
            CREATE TABLE feature_matrix (
                player_id       INTEGER NOT NULL,
                full_name       TEXT,
                season          TEXT NOT NULL,
                {cols_sql},
                PRIMARY KEY (player_id, season)
            )
        """)
        conn.commit()


# ─────────────────────────────────────────────
# LOAD RAW STATS
# ─────────────────────────────────────────────

def load_raw_stats() -> pd.DataFrame:
    """
    Join traditional_stats and advanced_stats on (player_id, season),
    filter by minimum games and minutes, and return a flat DataFrame
    of raw stat columns needed for feature engineering.

    Returns:
        DataFrame with one row per qualifying player-season.
    """
    logger.info("Loading raw stats from database...")
    with _get_conn() as conn:
        df = pd.read_sql_query(f"""
            SELECT
                p.player_id, p.full_name, t.season,
                t.gp, t.min,
                t.pts, t.stl, t.blk, t.fg3a, t.fg3_pct,
                a.ts_pct, a.usg_pct, a.ast_pct, a.ast_to_ratio,
                a.oreb_pct, a.dreb_pct, a.off_rating, a.def_rating,
                a.to_ratio, a.pie
            FROM traditional_stats t
            JOIN players p ON p.player_id = t.player_id
            JOIN advanced_stats a
                ON  a.player_id = t.player_id
                AND a.season    = t.season
            WHERE t.gp  >= {MIN_GAMES}
              AND t.min >= {MIN_MPG}
        """, conn)

    logger.info(
        f"Loaded {len(df)} player-seasons "
        f"({df['player_id'].nunique()} unique players, "
        f"{df['season'].nunique()} seasons)."
    )
    return df


# ─────────────────────────────────────────────
# ENGINEER FEATURES
# ─────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive the final 15 FEATURE_COLS from raw stat columns.

    Key transformations:
    - Counting stats (steals, blocks, 3PA) normalized to per-36 minutes
      so role players and starters are compared fairly.
    - fg3_pct NaN → 0.0 (player simply didn't attempt 3-pointers).
    - Rating columns filled with column median if missing.

    Args:
        df: DataFrame from load_raw_stats().

    Returns:
        DataFrame with all FEATURE_COLS present.
    """
    logger.info("Engineering features...")
    mpg = df["min"].replace(0, np.nan)

    df["fg3a_per36"] = (df["fg3a"] / mpg) * 36
    df["stl_per36"]  = (df["stl"]  / mpg) * 36
    df["blk_per36"]  = (df["blk"]  / mpg) * 36

    df["fg3_pct"] = df["fg3_pct"].fillna(0.0)

    for col in ["off_rating", "def_rating", "to_ratio", "pie",
                "ts_pct", "usg_pct", "ast_pct", "ast_to_ratio",
                "oreb_pct", "dreb_pct"]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns after engineering: {missing}")

    logger.info(f"All {len(FEATURE_COLS)} features ready.")
    return df


# ─────────────────────────────────────────────
# OUTLIER CLIPPING
# ─────────────────────────────────────────────

def clip_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Winsorize each feature at the 1st and 99th percentile to prevent
    small-sample outliers from distorting cluster centroids.

    Args:
        df: DataFrame with FEATURE_COLS present.

    Returns:
        DataFrame with outliers clipped.
    """
    logger.info("Clipping outliers...")
    for col in FEATURE_COLS:
        low  = df[col].quantile(OUTLIER_LOW)
        high = df[col].quantile(OUTLIER_HIGH)
        n    = (df[col] < low).sum() + (df[col] > high).sum()
        if n > 0:
            logger.debug(f"  Clipped {n} outliers in {col}.")
        df[col] = df[col].clip(lower=low, upper=high)
    return df


# ─────────────────────────────────────────────
# SCALE FEATURES
# ─────────────────────────────────────────────

def scale_features(
    df: pd.DataFrame,
    scaler: Optional[StandardScaler] = None,
) -> tuple[np.ndarray, StandardScaler]:
    """
    Standardize features to mean=0, std=1 using StandardScaler.
    K-Means uses Euclidean distance — unscaled features at different
    magnitudes (e.g. off_rating ~115 vs ts_pct ~0.55) would dominate
    distance calculations and break clustering.

    Args:
        df:     DataFrame with FEATURE_COLS present.
        scaler: Optional pre-fit scaler. If None, a new one is fit.

    Returns:
        Tuple of (scaled numpy array, fitted StandardScaler).
    """
    X = df[FEATURE_COLS].fillna(df[FEATURE_COLS].median())
    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)

    logger.info(
        f"Scaled {X_scaled.shape[0]} rows × {X_scaled.shape[1]} features. "
        f"Post-scaling mean: {X_scaled.mean():.4f} (target: 0.0)."
    )
    return X_scaled, scaler


# ─────────────────────────────────────────────
# SAVE ARTIFACTS
# ─────────────────────────────────────────────

def save_artifacts(
    df: pd.DataFrame,
    X_scaled: np.ndarray,
    scaler: StandardScaler,
):
    """
    Persist the feature matrix and scaler:
    - feature_matrix table in SQLite (unscaled, human-readable)
    - ml/feature_matrix_scaled.csv (used by clustering.py)
    - ml/feature_matrix_raw.csv (for manual inspection)
    - ml/scaler.pkl (needed by clustering.py for inverse transforms)

    Args:
        df:       DataFrame with player metadata + raw features.
        X_scaled: Scaled numpy array from scale_features().
        scaler:   Fitted StandardScaler from scale_features().
    """
    # write to DB
    _create_feature_table()
    out = df[["player_id", "full_name", "season"] + FEATURE_COLS].copy()
    with _get_conn() as conn:
        out.to_sql(
            "feature_matrix", conn,
            if_exists="append", index=False, method="multi",
        )
    logger.info(f"Wrote {len(out)} rows to feature_matrix table.")

    # scaled CSV — loaded by clustering.py
    scaled_df = df[["player_id", "full_name", "season"]].copy().reset_index(drop=True)
    scaled_df = pd.concat(
        [scaled_df, pd.DataFrame(X_scaled, columns=FEATURE_COLS)],
        axis=1,
    )
    scaled_df.to_csv(ML_DIR / "feature_matrix_scaled.csv", index=False)

    # raw CSV — human-readable
    out.to_csv(ML_DIR / "feature_matrix_raw.csv", index=False)

    # scaler pickle
    with open(ML_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    logger.info("Saved: feature_matrix_scaled.csv, feature_matrix_raw.csv, scaler.pkl")


# ─────────────────────────────────────────────
# ORCHESTRATOR
# ─────────────────────────────────────────────

def build_feature_matrix() -> tuple[pd.DataFrame, np.ndarray, StandardScaler]:
    """
    Full feature engineering pipeline:
    load → engineer → clip → scale → save.

    Returns:
        Tuple of (raw DataFrame, scaled numpy array, fitted scaler).
    """
    df       = load_raw_stats()
    df       = engineer_features(df)
    df       = clip_outliers(df)
    X_scaled, scaler = scale_features(df)
    save_artifacts(df, X_scaled, scaler)
    return df, X_scaled, scaler


# ─────────────────────────────────────────────
# MAIN — run standalone
# ─────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )
    df, X_scaled, scaler = build_feature_matrix()
    print(f"\n✓ Feature matrix: {X_scaled.shape[0]} players × {X_scaled.shape[1]} features\n")
