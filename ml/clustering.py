"""
ml/clustering.py

Clustering module for NBA Player DNA.
Loads the scaled feature matrix, runs PCA for visualization,
finds the optimal K using elbow + silhouette methods, fits the
final K-Means model, and saves all artifacts.

Usage:
    from ml.clustering import run_clustering
    km, pca, labels = run_clustering()
"""

import logging
import pickle
import sqlite3
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    DB_PATH, ML_DIR,
    FEATURE_COLS, K_MIN, K_MAX, KMEANS_INIT,
)

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# DB HELPER
# ─────────────────────────────────────────────

def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────

def load_scaled_matrix() -> tuple[pd.DataFrame, np.ndarray]:
    """
    Load the scaled feature matrix written by features.py.

    Returns:
        Tuple of (full DataFrame with metadata, scaled numpy array).
    """
    path = ML_DIR / "feature_matrix_scaled.csv"
    if not path.exists():
        raise FileNotFoundError(
            "ml/feature_matrix_scaled.csv not found — run features.py first."
        )
    df = pd.read_csv(path)
    X  = df[FEATURE_COLS].values
    logger.info(f"Loaded {X.shape[0]} player-seasons × {X.shape[1]} features.")
    return df, X


# ─────────────────────────────────────────────
# PCA
# ─────────────────────────────────────────────

def run_pca(X: np.ndarray) -> tuple[np.ndarray, PCA]:
    """
    Fit a 2-component PCA on the scaled feature matrix for visualization.
    Also logs the cumulative explained variance so you can see how much
    signal is captured in the 2D projection.

    Note: K-Means is run on the full 15-feature matrix, not the PCA
    projection — PCA here is for visualization only.

    Args:
        X: Scaled numpy array from load_scaled_matrix().

    Returns:
        Tuple of (2D coordinates array, fitted PCA model).
    """
    logger.info("Running PCA...")

    # log cumulative variance per component
    pca_full = PCA(random_state=42).fit(X)
    cumvar   = np.cumsum(pca_full.explained_variance_ratio_)
    for i, v in enumerate(cumvar):
        logger.debug(f"  PC{i+1}: {v:.3f} cumulative variance")
        if v >= 0.95:
            logger.info(f"  95% variance captured at {i+1} components.")
            break

    # fit 2D PCA for scatter plot
    pca2d = PCA(n_components=2, random_state=42)
    X_2d  = pca2d.fit_transform(X)
    var   = pca2d.explained_variance_ratio_.sum()
    logger.info(f"  2D PCA captures {var:.1%} of total variance.")

    with open(ML_DIR / "pca_model.pkl", "wb") as f:
        pickle.dump(pca2d, f)
    logger.info("  Saved pca_model.pkl.")

    return X_2d, pca2d


# ─────────────────────────────────────────────
# FIND OPTIMAL K
# ─────────────────────────────────────────────

def find_optimal_k(X: np.ndarray) -> int:
    """
    Evaluate K-Means for K in [K_MIN, K_MAX] using:
    - Inertia (elbow method) — measures within-cluster variance
    - Silhouette score — measures cluster separation (-1 to 1, higher better)

    Picks the K with the highest silhouette score as the default.
    You can override this in run_clustering() if a different K makes
    more basketball sense.

    Args:
        X: Scaled numpy array.

    Returns:
        Optimal K as determined by silhouette score.
    """
    logger.info(f"Evaluating K from {K_MIN} to {K_MAX}...")
    k_range   = range(K_MIN, min(K_MAX + 1, len(X)))
    inertias  = []
    silscores = []
    prev      = None

    logger.info(f"  {'K':>3}  {'Inertia':>10}  {'Silhouette':>11}  {'ΔInertia':>10}")
    for k in k_range:
        km      = KMeans(n_clusters=k, random_state=42,
                         n_init=KMEANS_INIT, max_iter=500)
        labels  = km.fit_predict(X)
        inertia = km.inertia_
        sil     = silhouette_score(X, labels) if k > 1 else 0.0
        delta   = (prev - inertia) if prev is not None else 0.0
        inertias.append(inertia)
        silscores.append(sil)
        prev = inertia
        logger.info(
            f"  {k:>3}  {inertia:>10.2f}  {sil:>11.4f}  {delta:>10.2f}"
        )

    best_k = list(k_range)[int(np.argmax(silscores))]
    logger.info(
        f"  → Best K by silhouette: {best_k} "
        f"(score: {max(silscores):.4f})"
    )

    # save elbow data for notebook visualization
    pd.DataFrame({
        "k": list(k_range),
        "inertia":   inertias,
        "silhouette": silscores,
    }).to_csv(ML_DIR / "elbow_data.csv", index=False)

    return best_k


# ─────────────────────────────────────────────
# FIT FINAL K-MEANS
# ─────────────────────────────────────────────

def fit_kmeans(X: np.ndarray, k: int) -> KMeans:
    """
    Fit the final K-Means model with n_init=KMEANS_INIT random starts
    to avoid local minima, then save it.

    Args:
        X: Scaled numpy array.
        k: Number of clusters.

    Returns:
        Fitted KMeans instance.
    """
    logger.info(f"Fitting K-Means with K={k}, n_init={KMEANS_INIT}...")
    km     = KMeans(n_clusters=k, random_state=42,
                    n_init=KMEANS_INIT, max_iter=500, tol=1e-5)
    labels = km.fit_predict(X)
    sil    = silhouette_score(X, labels)

    logger.info(f"  Inertia:    {km.inertia_:.2f}")
    logger.info(f"  Silhouette: {sil:.4f}")

    unique, counts = np.unique(labels, return_counts=True)
    for cid, cnt in zip(unique, counts):
        logger.info(f"  Cluster {cid}: {cnt} players")

    with open(ML_DIR / "kmeans_model.pkl", "wb") as f:
        pickle.dump(km, f)
    logger.info("  Saved kmeans_model.pkl.")

    return km


# ─────────────────────────────────────────────
# SAVE ASSIGNMENTS
# ─────────────────────────────────────────────

def save_assignments(
    df: pd.DataFrame,
    km: KMeans,
    X_2d: np.ndarray,
    scaler,
) -> pd.DataFrame:
    """
    Write cluster assignments and PCA coordinates to the
    player_archetypes table. Seeds the archetypes table with
    placeholder names (updated by archetype labeling step).
    Also saves a human-readable cluster_assignments.csv and
    centroids.csv.

    Args:
        df:    DataFrame with player metadata from load_scaled_matrix().
        km:    Fitted KMeans model.
        X_2d:  2D PCA coordinates from run_pca().
        scaler: Fitted StandardScaler for inverse-transforming centroids.

    Returns:
        DataFrame with cluster_id, pca_x, pca_y columns added.
    """
    df = df.copy()
    df["cluster_id"] = km.labels_
    df["pca_x"]      = X_2d[:, 0]
    df["pca_y"]      = X_2d[:, 1]

    # save centroids in raw stat units for archetype labeling
    centroids_raw = scaler.inverse_transform(km.cluster_centers_)
    pd.DataFrame(
        centroids_raw,
        columns=FEATURE_COLS,
        index=pd.Index(range(km.n_clusters), name="cluster_id"),
    ).to_csv(ML_DIR / "centroids.csv")

    # save readable assignments
    df[["player_id", "full_name", "season", "cluster_id",
        "pca_x", "pca_y"]].to_csv(
        ML_DIR / "cluster_assignments.csv", index=False
    )

    # write to DB — clear and rewrite so it's always consistent
    with _get_conn() as conn:
        conn.execute("DELETE FROM player_archetypes")
        conn.execute("DELETE FROM archetypes")

        for i in range(km.n_clusters):
            conn.execute(
                "INSERT OR IGNORE INTO archetypes "
                "(cluster_id, archetype_name) VALUES (?, ?)",
                (i, f"Cluster {i} (unlabeled)"),
            )

        for _, row in df.iterrows():
            conn.execute(
                """INSERT OR REPLACE INTO player_archetypes
                       (player_id, season, cluster_id,
                        archetype_name, pca_x, pca_y)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    int(row["player_id"]), row["season"],
                    int(row["cluster_id"]), None,
                    float(row["pca_x"]),   float(row["pca_y"]),
                ),
            )
        conn.commit()
        count = conn.execute(
            "SELECT COUNT(*) FROM player_archetypes"
        ).fetchone()[0]

    logger.info(
        f"Saved {count} player-season assignments to player_archetypes."
    )
    logger.info("Saved: centroids.csv, cluster_assignments.csv.")
    return df


# ─────────────────────────────────────────────
# ORCHESTRATOR
# ─────────────────────────────────────────────

def run_clustering(
    k_override: Optional[int] = None,
) -> tuple[KMeans, PCA, np.ndarray]:
    """
    Full clustering pipeline:
    load → PCA → find K → fit K-Means → save assignments.

    Args:
        k_override: Manually set K instead of using silhouette selection.
                    Useful if the elbow plot suggests a different K than
                    the silhouette score picks.

    Returns:
        Tuple of (fitted KMeans, fitted PCA, cluster labels array).
    """
    df, X    = load_scaled_matrix()
    X_2d, pca = run_pca(X)

    k = k_override or find_optimal_k(X)
    logger.info(f"Using K={k}{'  (override)' if k_override else ''}.")

    km = fit_kmeans(X, k)

    with open(ML_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    save_assignments(df, km, X_2d, scaler)
    return km, pca, km.labels_


# ─────────────────────────────────────────────
# MAIN — run standalone
# ─────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )
    km, pca, labels = run_clustering()
    print(f"\n✓ Clustering complete — K={km.n_clusters} archetypes\n")
