"""
tests/test_fit_score.py

Unit tests for the team fit scoring module (ml/fit_score.py).
Run with: python -m pytest tests/ -v

Tests cover:
  - fit score output shape and range
  - no duplicate players in ranked output
  - gap values are non-negative
  - empty team edge case
  - fit weights sum to 1.0
  - deduplication when player appears in multiple seasons
"""

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


# ─────────────────────────────────────────────
# FIXTURES
# ─────────────────────────────────────────────

@pytest.fixture(scope="module")
def db_conn():
    """Return a live connection to the test database."""
    from config import DB_PATH
    conn = sqlite3.connect(DB_PATH)
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def teams(db_conn):
    """Return all team IDs with roster data."""
    return pd.read_sql_query(
        "SELECT DISTINCT team_id FROM traditional_stats", db_conn
    )["team_id"].tolist()


@pytest.fixture(scope="module")
def first_team_id(teams):
    """Return the first team ID with roster data."""
    assert len(teams) > 0, "No teams found in database — run the pipeline first."
    return teams[0]


@pytest.fixture(scope="module")
def fit_result(first_team_id):
    """Run compute_fit for the first available team."""
    from ml.fit_score import compute_fit
    return compute_fit(team_id=first_team_id, min_mpg=5.0, min_gp=5, top_n=15)


# ─────────────────────────────────────────────
# FIT SCORE TESTS
# ─────────────────────────────────────────────

class TestComputeFit:
    def test_returns_required_keys(self, fit_result):
        """Result dict must have all four expected keys."""
        assert "team_name"  in fit_result
        assert "roster"     in fit_result
        assert "gap"        in fit_result
        assert "ranked"     in fit_result

    def test_team_name_is_string(self, fit_result):
        assert isinstance(fit_result["team_name"], str)
        assert len(fit_result["team_name"]) > 0

    def test_roster_is_dataframe(self, fit_result):
        assert isinstance(fit_result["roster"], pd.DataFrame)

    def test_ranked_is_dataframe(self, fit_result):
        assert isinstance(fit_result["ranked"], pd.DataFrame)

    def test_fit_score_range(self, fit_result):
        """All fit scores must be between 0 and 100."""
        ranked = fit_result["ranked"]
        if ranked.empty:
            pytest.skip("No candidates returned — database may have limited data.")
        assert ranked["fit_score"].between(0, 100).all(), (
            f"Fit scores out of range: {ranked['fit_score'].describe()}"
        )

    def test_no_duplicate_players(self, fit_result):
        """Each player should appear at most once in ranked output."""
        ranked = fit_result["ranked"]
        if ranked.empty:
            pytest.skip("No candidates returned.")
        assert ranked["player_id"].nunique() == len(ranked), (
            "Duplicate player_ids found in ranked output."
        )

    def test_gap_values_non_negative(self, fit_result):
        """Archetype gaps must all be >= 0 (clamped at 0)."""
        gap = fit_result["gap"]
        assert isinstance(gap, dict)
        for arch, val in gap.items():
            assert val >= 0, f"Negative gap for archetype '{arch}': {val}"

    def test_gap_values_at_most_1(self, fit_result):
        """Archetype gaps can't exceed 1.0 (ideal share is ≤ 1)."""
        for arch, val in fit_result["gap"].items():
            assert val <= 1.0, f"Gap > 1.0 for archetype '{arch}': {val}"

    def test_ranked_has_expected_columns(self, fit_result):
        """Ranked DataFrame must include key columns."""
        ranked = fit_result["ranked"]
        if ranked.empty:
            pytest.skip("No candidates returned.")
        for col in ["player_id", "full_name", "archetype_name", "fit_score"]:
            assert col in ranked.columns, f"Missing column: {col}"

    def test_ranked_sorted_descending(self, fit_result):
        """Ranked output must be sorted by fit_score descending."""
        ranked = fit_result["ranked"]
        if len(ranked) < 2:
            pytest.skip("Not enough candidates to test sort order.")
        scores = ranked["fit_score"].values
        assert (scores[:-1] >= scores[1:]).all(), (
            "Ranked output is not sorted by fit_score descending."
        )

    def test_candidates_not_on_team(self, fit_result, first_team_id, db_conn):
        """Ranked candidates must not be on the selected team."""
        ranked = fit_result["ranked"]
        if ranked.empty:
            pytest.skip("No candidates returned.")

        player_ids = ranked["player_id"].tolist()
        placeholders = ",".join("?" * len(player_ids))
        on_team = pd.read_sql_query(
            f"SELECT DISTINCT player_id FROM traditional_stats "
            f"WHERE team_id = ? AND player_id IN ({placeholders})",
            db_conn,
            params=[first_team_id] + player_ids,
        )
        assert len(on_team) == 0, (
            f"Candidates from the selected team appeared in ranked output: "
            f"{on_team['player_id'].tolist()}"
        )


class TestEmptyTeam:
    def test_empty_team_returns_empty_ranked(self):
        """Team with no data should return empty ranked DataFrame."""
        from ml.fit_score import compute_fit
        result = compute_fit(team_id=999999, min_mpg=5.0, min_gp=1, top_n=10)
        assert result["ranked"].empty

    def test_empty_team_does_not_raise(self):
        """compute_fit must not raise for a nonexistent team_id."""
        from ml.fit_score import compute_fit
        try:
            compute_fit(team_id=999999, min_mpg=5.0, min_gp=1, top_n=10)
        except Exception as exc:
            pytest.fail(f"compute_fit raised unexpectedly: {exc}")


class TestFitWeights:
    def test_weights_sum_to_one(self):
        """FIT_WEIGHTS in config must sum to exactly 1.0."""
        from config import FIT_WEIGHTS
        total = sum(FIT_WEIGHTS.values())
        assert abs(total - 1.0) < 1e-9, (
            f"FIT_WEIGHTS sum to {total}, expected 1.0"
        )

    def test_all_weights_positive(self):
        """All individual weights must be > 0."""
        from config import FIT_WEIGHTS
        for key, val in FIT_WEIGHTS.items():
            assert val > 0, f"Weight for '{key}' is not positive: {val}"


class TestGetAllTeams:
    def test_returns_dataframe(self):
        from ml.fit_score import get_all_teams
        teams = get_all_teams()
        assert isinstance(teams, pd.DataFrame)

    def test_has_required_columns(self):
        from ml.fit_score import get_all_teams
        teams = get_all_teams()
        for col in ["team_id", "full_name", "abbreviation"]:
            assert col in teams.columns


class TestGetAllArchetypes:
    def test_returns_list(self):
        from ml.fit_score import get_all_archetypes
        archetypes = get_all_archetypes()
        assert isinstance(archetypes, list)

    def test_archetypes_are_strings(self):
        from ml.fit_score import get_all_archetypes
        archetypes = get_all_archetypes()
        for arch in archetypes:
            assert isinstance(arch, str) and len(arch) > 0
