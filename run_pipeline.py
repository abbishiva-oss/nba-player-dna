"""
run_pipeline.py

Single-command CLI that runs the entire NBA Player DNA pipeline
in the correct order. Pass --skip-shots to skip the slow shot
chart fetch (useful for quick reruns after initial build).

Usage:
    python run_pipeline.py                  # full run
    python run_pipeline.py --skip-shots     # skip shot chart fetch
    python run_pipeline.py --ml-only        # re-run ML pipeline only
    python run_pipeline.py --k 8            # force K=8 clusters
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# ─────────────────────────────────────────────
# LOGGING SETUP
# must be configured before any module imports
# ─────────────────────────────────────────────

LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "pipeline.log", mode="w"),
    ],
)
logger = logging.getLogger("run_pipeline")


# ─────────────────────────────────────────────
# PIPELINE STAGES
# ─────────────────────────────────────────────

def stage_setup():
    """Initialize database schema and folder structure."""
    from database.db_utils import create_tables
    logger.info("Stage 1/6 — Database setup")
    create_tables()
    logger.info("  ✓ Schema created.")


def stage_players():
    """Fetch players and teams from nba_api static data."""
    from pipeline.fetch_players import fetch_teams, fetch_players
    logger.info("Stage 2/6 — Players & teams")
    n_teams   = fetch_teams()
    n_players = fetch_players()
    logger.info(f"  ✓ {n_teams} teams, {n_players} players.")


def stage_stats():
    """Fetch traditional and advanced stats for all seasons."""
    from pipeline.fetch_stats import fetch_all_stats
    logger.info("Stage 3/6 — Traditional + advanced stats (~2-3 min)")
    results = fetch_all_stats()
    total = sum(results["traditional"].values())
    logger.info(f"  ✓ {total} player-season rows.")


def stage_shots():
    """Fetch shot chart data for all qualified players."""
    from pipeline.fetch_shots import fetch_all_shots
    logger.info("Stage 4/6 — Shot logs (~15-30 min)")
    results = fetch_all_shots()
    total   = sum(results.values())
    logger.info(f"  ✓ {total:,} shot attempts.")


def stage_features():
    """Engineer feature matrix and scale."""
    from ml.features import build_feature_matrix
    logger.info("Stage 5/6 — Feature engineering")
    df, X_scaled, scaler = build_feature_matrix()
    logger.info(f"  ✓ Feature matrix: {X_scaled.shape[0]} × {X_scaled.shape[1]}.")
    return df, X_scaled, scaler


def stage_clustering(k_override=None):
    """Run PCA, find K, fit K-Means, save archetypes."""
    from ml.clustering import run_clustering
    logger.info("Stage 6/6 — PCA + K-Means clustering")
    km, pca, labels = run_clustering(k_override=k_override)
    logger.info(f"  ✓ K={km.n_clusters} archetypes identified.")
    return km


# ─────────────────────────────────────────────
# VALIDATION
# ─────────────────────────────────────────────

def validate():
    """Quick post-run check that all expected artifacts exist."""
    import sqlite3
    from config import DB_PATH, ML_DIR

    logger.info("Running post-pipeline validation...")
    errors = []

    # check DB tables
    conn = sqlite3.connect(DB_PATH)
    min_rows = {
        "players": 20, "teams": 30, "traditional_stats": 100,
        "advanced_stats": 100, "player_archetypes": 20,
        "archetypes": 1, "feature_matrix": 20,
    }
    for table, threshold in min_rows.items():
        count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        if count < threshold:
            errors.append(f"{table}: only {count} rows (expected ≥{threshold})")
        else:
            logger.info(f"  ✓ {table}: {count} rows")
    conn.close()

    # check ML artifacts
    for fname in ["kmeans_model.pkl", "pca_model.pkl", "scaler.pkl", "centroids.csv"]:
        path = ML_DIR / fname
        if not path.exists() or path.stat().st_size == 0:
            errors.append(f"ml/{fname} missing or empty")
        else:
            logger.info(f"  ✓ ml/{fname}")

    if errors:
        logger.error("Validation FAILED:")
        for e in errors:
            logger.error(f"  ✗ {e}")
        return False

    logger.info("All validation checks passed.")
    return True


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="NBA Player DNA — full data + ML pipeline"
    )
    parser.add_argument(
        "--skip-shots", action="store_true",
        help="Skip shot chart fetch (saves ~15-30 min on reruns)"
    )
    parser.add_argument(
        "--ml-only", action="store_true",
        help="Skip all data fetching, re-run ML pipeline only"
    )
    parser.add_argument(
        "--k", type=int, default=None,
        help="Force a specific number of clusters instead of auto-selecting"
    )
    args = parser.parse_args()

    start = time.time()

    logger.info("=" * 60)
    logger.info("NBA Player DNA — Pipeline Start")
    logger.info("=" * 60)

    try:
        if not args.ml_only:
            stage_setup()
            stage_players()
            stage_stats()
            if not args.skip_shots:
                stage_shots()
            else:
                logger.info("Stage 4/6 — Shot logs SKIPPED (--skip-shots)")

        stage_features()
        km = stage_clustering(k_override=args.k)

        valid = validate()

        elapsed = time.time() - start
        logger.info("=" * 60)
        logger.info(f"Pipeline complete in {elapsed/60:.1f} minutes.")
        logger.info(f"K={km.n_clusters} archetypes identified.")
        if not valid:
            logger.warning("Some validation checks failed — review logs above.")
        logger.info("Next: run archetype labeling, then launch the dashboard.")
        logger.info("  python scripts/day6_archetypes_and_fit.py")
        logger.info("  streamlit run dashboard/app.py")
        logger.info("=" * 60)

    except Exception as exc:
        logger.exception(f"Pipeline failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
