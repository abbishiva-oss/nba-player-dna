"""
dashboard/app.py — NBA Player DNA Dashboard
Run with: streamlit run dashboard/app.py
"""

import sqlite3
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st

# ── path setup ─────────────────────────────────────────────────────────────────
# makes imports work regardless of where streamlit is launched from
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

DB_PATH = ROOT / "database" / "nba.db"

# ── archetype color palette ────────────────────────────────────────────────────
# consistent colors across all pages — add more if you have >8 archetypes
ARCHETYPE_COLORS = [
    "#E84855",  # red
    "#3A86FF",  # blue
    "#06D6A0",  # teal
    "#FFB703",  # amber
    "#8338EC",  # purple
    "#FB5607",  # orange
    "#2DC653",  # green
    "#023E8A",  # navy
]


# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="NBA Player DNA",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── global styles ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* tighten default streamlit padding */
    .block-container { padding-top: 1.5rem; padding-bottom: 1rem; }

    /* stat card grid */
    .stat-grid { display: flex; flex-wrap: wrap; gap: 12px; margin: 12px 0; }
    .stat-card {
        background: #1e1e2e;
        border: 1px solid #2a2a3e;
        border-radius: 10px;
        padding: 14px 18px;
        min-width: 110px;
        flex: 1;
        text-align: center;
    }
    .stat-label { font-size: 11px; color: #888; text-transform: uppercase;
                  letter-spacing: .06em; margin-bottom: 4px; }
    .stat-value { font-size: 24px; font-weight: 600; color: #fff; }
    .stat-sub   { font-size: 11px; color: #666; margin-top: 2px; }

    /* archetype badge */
    .archetype-badge {
        display: inline-block;
        padding: 5px 14px;
        border-radius: 99px;
        font-size: 13px;
        font-weight: 500;
        margin-bottom: 8px;
    }

    /* section headers */
    .section-header {
        font-size: 13px;
        font-weight: 500;
        letter-spacing: .05em;
        text-transform: uppercase;
        color: #888;
        margin: 20px 0 10px;
        border-bottom: 1px solid #2a2a3e;
        padding-bottom: 6px;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DATABASE HELPERS
# ─────────────────────────────────────────────

@st.cache_resource
def get_conn():
    """Cached DB connection — shared across reruns."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@st.cache_data(ttl=300)
def load_all_players() -> pd.DataFrame:
    """Load all players with their archetype and stats for search + scatter."""
    return pd.read_sql_query("""
        SELECT
            p.player_id,
            p.full_name,
            pa.archetype_name,
            pa.cluster_id,
            pa.pca_x,
            pa.pca_y,
            t.season,
            t.pts,  t.reb,   t.ast,  t.stl,   t.blk,
            t.fg_pct, t.fg3_pct, t.ft_pct,
            t.fg3a, t.tov, t.oreb, t.dreb,
            t.min, t.gp, t.plus_minus,
            a.ts_pct,    a.usg_pct,  a.pie,
            a.net_rating, a.off_rating, a.def_rating,
            a.ast_pct,   a.oreb_pct,  a.dreb_pct
        FROM players p
        JOIN player_archetypes pa ON pa.player_id = p.player_id
        JOIN traditional_stats t
            ON  t.player_id = p.player_id
            AND t.season    = pa.season
        JOIN advanced_stats a
            ON  a.player_id = p.player_id
            AND a.season    = pa.season
        ORDER BY p.full_name
    """, get_conn())


@st.cache_data(ttl=300)
def load_feature_matrix() -> pd.DataFrame:
    """Load the feature matrix (with per-36 derived columns) from the database."""
    return pd.read_sql_query(
        "SELECT * FROM feature_matrix", get_conn()
    )


@st.cache_data(ttl=300)
def load_shot_logs(player_id: int) -> pd.DataFrame:
    """Load shot chart data for a specific player."""
    return pd.read_sql_query(f"""
        SELECT loc_x, loc_y, shot_made_flag, zone_basic, action_type, shot_distance
        FROM shot_logs
        WHERE player_id = {player_id}
    """, get_conn())


@st.cache_data(ttl=300)
def load_archetypes() -> pd.DataFrame:
    """Return all archetype definitions as a DataFrame."""
    return pd.read_sql_query(
        "SELECT cluster_id, archetype_name FROM archetypes ORDER BY cluster_id",
        get_conn()
    )


# ─────────────────────────────────────────────
# COLOR HELPERS
# ─────────────────────────────────────────────

def build_color_map(df: pd.DataFrame) -> dict:
    """Map each archetype name to a consistent hex color."""
    archetypes = sorted(df["archetype_name"].dropna().unique())
    return {a: ARCHETYPE_COLORS[i % len(ARCHETYPE_COLORS)] for i, a in enumerate(archetypes)}


def hex_to_rgba(hex_color: str, alpha: float = 0.15) -> str:
    """Convert a hex color string to an rgba() CSS string with the given alpha."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# ─────────────────────────────────────────────
# COMPONENT: PCA SCATTER PLOT
# all players plotted by their 2D PCA coordinates
# selected player is highlighted with a larger marker + label
# ─────────────────────────────────────────────

def render_pca_scatter(all_players: pd.DataFrame, selected_player: pd.Series,
                       color_map: dict) -> go.Figure:
    """2D PCA scatter of all players; highlights the selected player."""
    fig = go.Figure()

    # one trace per archetype so legend works cleanly
    for archetype, color in color_map.items():
        mask = all_players["archetype_name"] == archetype
        sub  = all_players[mask]
        if sub.empty:
            continue

        # dim out non-selected players slightly
        is_selected = sub["player_id"] == selected_player["player_id"]

        fig.add_trace(go.Scatter(
            x=sub["pca_x"],
            y=sub["pca_y"],
            mode="markers",
            name=archetype,
            marker=dict(
                size=np.where(is_selected, 16, 9),
                color=color,
                opacity=np.where(is_selected, 1.0, 0.45).tolist(),
                line=dict(
                    color=np.where(is_selected, "#ffffff", color).tolist(),
                    width=np.where(is_selected, 2.5, 0).tolist(),
                ),
            ),
            text=sub["full_name"],
            customdata=sub[["archetype_name", "pts", "ast", "reb"]].values,
            hovertemplate=(
                "<b>%{text}</b><br>"
                "%{customdata[0]}<br>"
                "PTS %{customdata[1]:.1f}  "
                "AST %{customdata[2]:.1f}  "
                "REB %{customdata[3]:.1f}"
                "<extra></extra>"
            ),
        ))

    # label the selected player
    fig.add_annotation(
        x=selected_player["pca_x"],
        y=selected_player["pca_y"],
        text=f"  {selected_player['full_name']}",
        showarrow=False,
        font=dict(size=12, color="#ffffff"),
        xanchor="left",
    )

    fig.update_layout(
        height=420,
        plot_bgcolor="#0f0f1a",
        paper_bgcolor="#0f0f1a",
        font=dict(color="#ccc", size=11),
        legend=dict(
            orientation="h",
            yanchor="bottom", y=1.01,
            xanchor="left",   x=0,
            font=dict(size=11),
        ),
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis=dict(
            title="PC1", showgrid=True,
            gridcolor="#1e1e2e", zeroline=False,
        ),
        yaxis=dict(
            title="PC2", showgrid=True,
            gridcolor="#1e1e2e", zeroline=False,
        ),
    )
    return fig


# ─────────────────────────────────────────────
# COMPONENT: SHOT CHART
# draws an NBA half-court and plots each shot attempt
# green = made, red = missed
# ─────────────────────────────────────────────

def draw_court(fig: go.Figure, line_color: str = "#444444"):
    """Add NBA court markings to a plotly figure."""
    lw = dict(color=line_color, width=1.5)

    # outer boundary
    fig.add_shape(type="rect", x0=-250, y0=-47.5, x1=250, y1=422.5, line=lw)

    # paint / key
    fig.add_shape(type="rect", x0=-80, y0=-47.5, x1=80,  y1=142.5, line=lw)

    # free throw circle (top half)
    theta_ft = np.linspace(0, np.pi, 60)
    fig.add_trace(go.Scatter(
        x=60 * np.cos(theta_ft), y=142.5 + 60 * np.sin(theta_ft),
        mode="lines", line=dict(color=line_color, width=1.5),
        showlegend=False, hoverinfo="skip",
    ))

    # free throw circle (bottom half dashed)
    fig.add_trace(go.Scatter(
        x=60 * np.cos(theta_ft), y=142.5 - 60 * np.sin(theta_ft),
        mode="lines", line=dict(color=line_color, width=1.5, dash="dash"),
        showlegend=False, hoverinfo="skip",
    ))

    # restricted area
    theta_ra = np.linspace(0, np.pi, 60)
    fig.add_trace(go.Scatter(
        x=40 * np.cos(theta_ra), y=40 * np.sin(theta_ra),
        mode="lines", line=dict(color=line_color, width=1.5),
        showlegend=False, hoverinfo="skip",
    ))

    # three point arc
    theta_3 = np.linspace(np.radians(22), np.radians(158), 100)
    fig.add_trace(go.Scatter(
        x=237.5 * np.cos(theta_3),
        y=237.5 * np.sin(theta_3) - 5,
        mode="lines", line=dict(color=line_color, width=1.5),
        showlegend=False, hoverinfo="skip",
    ))

    # corner 3 lines
    for x_sign in [-1, 1]:
        fig.add_shape(type="line",
                      x0=x_sign * 220, y0=-47.5,
                      x1=x_sign * 220, y1=92.5, line=lw)

    # backboard
    fig.add_shape(type="line", x0=-30, y0=-7.5, x1=30, y1=-7.5, line=lw)

    # basket
    fig.add_shape(type="circle",
                  x0=-7.5, y0=-7.5, x1=7.5, y1=7.5, line=lw)

    return fig


def render_percentile_chart(all_players: pd.DataFrame, row: pd.Series,
                            archetype_color: str) -> go.Figure:
    """Horizontal bar chart of the player's percentile rank (0-100) vs. all
    players in the same season, for a set of headline stats."""
    stats = [
        ("PTS",     "pts"),
        ("REB",     "reb"),
        ("AST",     "ast"),
        ("TS%",     "ts_pct"),
        ("USG%",    "usg_pct"),
        ("NET RTG", "net_rating"),
        ("PIE",     "pie"),
    ]

    season = row["season"]
    peers  = all_players[all_players["season"] == season]

    labels      = []
    percentiles = []
    for label, col in stats:
        values = peers[col].dropna().values.astype(np.float64)
        value  = row[col]
        if len(values) == 0 or pd.isna(value):
            pct = 0.0
        else:
            # percentile rank: share of peers the player is at or above
            pct = (values <= value).sum() / len(values) * 100.0
        labels.append(label)
        percentiles.append(round(pct))

    fig = go.Figure(go.Bar(
        x=percentiles,
        y=labels,
        orientation="h",
        marker=dict(color=archetype_color),
        text=[f"{p}" for p in percentiles],
        textposition="outside",
        textfont=dict(color="#fff", size=12),
        hovertemplate="%{y}: %{x}th percentile<extra></extra>",
    ))

    fig.update_layout(
        title=dict(
            text="League Percentile Rankings",
            font=dict(size=15, color="#fff"),
            x=0.01,
        ),
        height=480,
        plot_bgcolor="#0f0f1a",
        paper_bgcolor="#0f0f1a",
        font=dict(color="#ccc"),
        showlegend=False,
        margin=dict(l=10, r=30, t=50, b=10),
        xaxis=dict(range=[0, 105], showgrid=True, gridcolor="#1e1e2e",
                   zeroline=False, title="Percentile"),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def render_shot_chart(shots: pd.DataFrame, player_name: str,
                      archetype_color: str) -> go.Figure:
    """Draw an NBA half-court shot chart with makes/misses colored differently."""
    fig = go.Figure()

    if shots.empty:
        fig.add_annotation(
            text="No shot data available for this player",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=14, color="#888"),
        )
    else:
        made   = shots[shots["shot_made_flag"] == 1]
        missed = shots[shots["shot_made_flag"] == 0]

        # missed shots
        fig.add_trace(go.Scatter(
            x=missed["loc_x"], y=missed["loc_y"],
            mode="markers",
            name="Missed",
            marker=dict(
                size=6, color="#E84855", opacity=0.55,
                symbol="x",
                line=dict(width=1, color="#E84855"),
            ),
            customdata=missed[["action_type", "shot_distance"]].values,
            hovertemplate=(
                "<b>Missed</b><br>"
                "%{customdata[0]}<br>"
                "%{customdata[1]:.0f} ft"
                "<extra></extra>"
            ),
        ))

        # made shots
        fig.add_trace(go.Scatter(
            x=made["loc_x"], y=made["loc_y"],
            mode="markers",
            name="Made",
            marker=dict(
                size=7, color="#06D6A0", opacity=0.70,
                symbol="circle",
                line=dict(width=0.5, color="white"),
            ),
            customdata=made[["action_type", "shot_distance"]].values,
            hovertemplate=(
                "<b>Made</b><br>"
                "%{customdata[0]}<br>"
                "%{customdata[1]:.0f} ft"
                "<extra></extra>"
            ),
        ))

        # fg% annotation by zone
        if "zone_basic" in shots.columns:
            zone_stats = (
                shots.groupby("zone_basic")["shot_made_flag"]
                .agg(["mean", "count"])
                .reset_index()
            )
            zone_stats.columns = ["zone", "fg_pct", "attempts"]

    # draw court
    fig = draw_court(fig)

    total   = len(shots)
    n_made  = shots["shot_made_flag"].sum() if not shots.empty else 0
    fg_pct  = n_made / total * 100 if total > 0 else 0

    fig.update_layout(
        title=dict(
            text=f"{player_name} — Shot Chart  "
                 f"<span style='font-size:13px;color:#888'>"
                 f"{int(n_made)}/{total} FG ({fg_pct:.1f}%)</span>",
            font=dict(size=15, color="#fff"),
            x=0.01,
        ),
        height=480,
        plot_bgcolor="#0f0f1a",
        paper_bgcolor="#0f0f1a",
        font=dict(color="#ccc"),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom", y=1.01,
            xanchor="right",  x=1,
        ),
        margin=dict(l=10, r=10, t=50, b=10),
        xaxis=dict(range=[-260, 260], showgrid=False,
                   zeroline=False, showticklabels=False),
        yaxis=dict(range=[-60, 440], showgrid=False,
                   zeroline=False, showticklabels=False,
                   scaleanchor="x"),
    )
    return fig


# ─────────────────────────────────────────────
# COMPONENT: STAT CARDS
# ─────────────────────────────────────────────

def stat_card(label: str, value, sub: str = "") -> str:
    """Return HTML for a single stat card."""
    return f"""
    <div class="stat-card">
        <div class="stat-label">{label}</div>
        <div class="stat-value">{value}</div>
        <div class="stat-sub">{sub}</div>
    </div>"""


def render_stat_cards(row: pd.Series):
    """Render the main stat card row for a player."""
    cards = [
        stat_card("PTS",    f"{row['pts']:.1f}",    "per game"),
        stat_card("REB",    f"{row['reb']:.1f}",    "per game"),
        stat_card("AST",    f"{row['ast']:.1f}",    "per game"),
        stat_card("STL",    f"{row['stl']:.1f}",    "per game"),
        stat_card("BLK",    f"{row['blk']:.1f}",    "per game"),
        stat_card("TS%",    f"{row['ts_pct']:.1%}", "true shooting"),
        stat_card("USG%",   f"{row['usg_pct']:.1f}","usage rate"),
        stat_card("NET RTG",f"{row['net_rating']:+.1f}", "per 100 poss"),
    ]
    st.markdown(
        '<div class="stat-grid">' + "".join(cards) + "</div>",
        unsafe_allow_html=True,
    )


def render_advanced_cards(row: pd.Series):
    """Render shooting % and on/off rating stat cards for a player."""
    cards = [
        stat_card("FG%",    f"{row['fg_pct']:.1%}",  "field goal %"),
        stat_card("3P%",    f"{row['fg3_pct']:.1%}", "three point %"),
        stat_card("FT%",    f"{row['ft_pct']:.1%}",  "free throw %"),
        stat_card("AST%",   f"{row['ast_pct']:.1f}", "ast pct"),
        stat_card("OREB%",  f"{row['oreb_pct']:.1f}","off reb pct"),
        stat_card("DREB%",  f"{row['dreb_pct']:.1f}","def reb pct"),
        stat_card("ORTG",   f"{row['off_rating']:.0f}", "off rating"),
        stat_card("DRTG",   f"{row['def_rating']:.0f}", "def rating"),
    ]
    st.markdown(
        '<div class="stat-grid">' + "".join(cards) + "</div>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────
# SIDEBAR — NAVIGATION
# ─────────────────────────────────────────────

def render_sidebar():
    """Render the sidebar navigation and return the selected page name."""
    with st.sidebar:
        st.markdown("## 🏀 NBA Player DNA")
        st.markdown(
            "Player archetype clustering and team fit engine "
            "built with K-Means + PCA on real NBA stats."
        )
        st.divider()

        page = st.radio(
            "Navigate",
            ["Player Profile", "Player Comparison", "League Overview", "Season Trends", "Team Fit Analyzer"],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown(
            "<div style='font-size:12px;color:#666'>"
            "Data: Basketball Reference · 2023–24 to 2025–26<br>"
            "Model: K-Means + PCA · scikit-learn<br><br>"
            "<a href='https://github.com/YOUR_USERNAME/nba-player-dna' "
            "style='color:#3A86FF'>GitHub ↗</a>"
            "</div>",
            unsafe_allow_html=True,
        )

    return page


# ─────────────────────────────────────────────
# PAGE 1 — PLAYER PROFILE
# ─────────────────────────────────────────────

def page_player_profile(all_players: pd.DataFrame, color_map: dict):
    """Render the Player Profile page: search, stat cards, shot chart, PCA scatter."""
    st.markdown("## Player Profile")

    # ── search ──────────────────────────────────────────────────────────────────
    player_names = sorted(all_players["full_name"].unique())
    selected_name = st.selectbox(
        "Search for a player",
        player_names,
        index=player_names.index("LeBron James") if "LeBron James" in player_names else 0,
    )

    player_rows = all_players[all_players["full_name"] == selected_name]
    if player_rows.empty:
        st.warning("No data found for this player.")
        return

    # if multiple seasons, show most recent
    player_rows = player_rows.sort_values("season", ascending=False)
    row         = player_rows.iloc[0]
    player_id   = int(row["player_id"])
    archetype   = row["archetype_name"]
    color       = color_map.get(archetype, "#888888")

    # ── header ──────────────────────────────────────────────────────────────────
    col_name, col_badge = st.columns([3, 1])
    with col_name:
        st.markdown(f"### {selected_name}")
        seasons_str = "  ·  ".join(sorted(player_rows["season"].unique(), reverse=True))
        st.markdown(
            f"<span style='color:#888;font-size:13px'>{seasons_str}</span>",
            unsafe_allow_html=True,
        )
    with col_badge:
        st.markdown(
            f"<div class='archetype-badge' "
            f"style='background:{hex_to_rgba(color,0.25)};color:{color};border:1px solid {color}'>"
            f"{archetype}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<span style='font-size:12px;color:#666'>"
            f"{int(row['gp'])} GP · {row['min']:.1f} MPG · {row['season']}</span>",
            unsafe_allow_html=True,
        )

    st.markdown("<div class='section-header'>Core Stats</div>", unsafe_allow_html=True)
    render_stat_cards(row)

    st.markdown("<div class='section-header'>Advanced Stats</div>", unsafe_allow_html=True)
    render_advanced_cards(row)

    # ── multi-season comparison ──────────────────────────────────────────────────
    if len(player_rows) > 1:
        st.markdown("<div class='section-header'>Season Comparison</div>", unsafe_allow_html=True)
        season_display = player_rows[
            ["season", "pts", "reb", "ast", "ts_pct", "usg_pct", "net_rating", "pie"]
        ].copy()
        season_display.columns = ["Season","PTS","REB","AST","TS%","USG%","NET RTG","PIE"]
        season_display = season_display.set_index("Season")
        st.dataframe(season_display.style.format({
            "PTS": "{:.1f}", "REB": "{:.1f}", "AST": "{:.1f}",
            "TS%": "{:.1%}", "USG%": "{:.1f}", "NET RTG": "{:+.1f}", "PIE": "{:.3f}",
        }), width='stretch')

    # ── plots ────────────────────────────────────────────────────────────────────
    chart_col, scatter_col = st.columns([1, 1], gap="medium")

    with scatter_col:
        st.markdown("<div class='section-header'>Player DNA — PCA Scatter</div>",
                    unsafe_allow_html=True)
        st.markdown(
            "<div style='font-size:12px;color:#666;margin-bottom:8px'>"
            "Players closer together play more similarly. "
            "Your selected player is highlighted.</div>",
            unsafe_allow_html=True,
        )
        pca_fig = render_pca_scatter(all_players, row, color_map)
        st.plotly_chart(pca_fig, width='stretch', config={"displayModeBar": False})

    with chart_col:
        st.markdown("<div class='section-header'>League Percentile Rankings</div>",
                    unsafe_allow_html=True)
        st.markdown(
            "<div style='font-size:12px;color:#666;margin-bottom:8px'>"
            "Where the player ranks against every player in the "
            f"{row['season']} season (0–100).</div>",
            unsafe_allow_html=True,
        )
        pct_fig = render_percentile_chart(all_players, row, color)
        st.plotly_chart(pct_fig, width='stretch', config={"displayModeBar": False})

    # ── similar players ──────────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Most Similar Players</div>",
                unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:12px;color:#666;margin-bottom:10px'>"
        "Players most statistically similar based on Euclidean distance "
        "across all 15 clustering features.</div>",
        unsafe_allow_html=True,
    )

    try:
        fm = load_feature_matrix()
        target_row = fm[fm["player_id"] == player_id]
        if not target_row.empty and not fm.empty:
            from config import FEATURE_COLS as _FC
            target_vec = target_row.iloc[0][_FC].values.astype(np.float64)
            others     = fm[fm["player_id"] != player_id].copy()
            if not others.empty:
                X_others = others[_FC].values.astype(np.float64)
                dists    = np.sqrt(((X_others - target_vec) ** 2).sum(axis=1))
                others["distance"]   = dists
                others["similarity"] = (1 / (1 + dists) * 100).round(1)
                top5 = (
                    others.sort_values("distance")
                    .drop_duplicates(subset=["player_id"])
                    .head(5)
                    .merge(
                        all_players[["player_id", "archetype_name"]].drop_duplicates("player_id"),
                        on="player_id", how="left",
                    )
                )
                sim_cols = st.columns(5)
                for col_ui, (_, sim_row) in zip(sim_cols, top5.iterrows()):
                    sim_arch  = sim_row.get("archetype_name", "")
                    sim_color = color_map.get(sim_arch, "#888")
                    with col_ui:
                        st.markdown(
                            f"<div style='text-align:center;padding:10px 4px;"
                            f"background:#1e1e2e;border-radius:8px;"
                            f"border:1px solid {hex_to_rgba(sim_color,0.4)}'>"
                            f"<div style='font-size:12px;font-weight:500;color:#fff'>"
                            f"{sim_row['full_name']}</div>"
                            f"<div style='font-size:11px;color:{sim_color};margin-top:4px'>"
                            f"{sim_arch}</div>"
                            f"<div style='font-size:13px;font-weight:600;color:#fff;margin-top:6px'>"
                            f"{sim_row['similarity']:.0f}%</div>"
                            f"<div style='font-size:10px;color:#555'>similarity</div>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
    except Exception:
        pass


# ─────────────────────────────────────────────
# PAGE 2 — PLAYER COMPARISON
# ─────────────────────────────────────────────

def render_radar_chart(
    p1_vals: list, p2_vals: list,
    p1_name: str, p2_name: str,
    labels: list, colors: tuple,
) -> go.Figure:
    """
    Build a radar (spider) chart comparing two players across
    8 normalized dimensions. Values are normalized 0–1 across
    all players in the feature matrix so comparisons are fair.
    """
    theta = labels + [labels[0]]
    v1    = p1_vals + [p1_vals[0]]
    v2    = p2_vals + [p2_vals[0]]

    fig = go.Figure()
    for vals, name, color in [(v1, p1_name, colors[0]), (v2, p2_name, colors[1])]:
        r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
        fig.add_trace(go.Scatterpolar(
            r=vals, theta=theta,
            fill="toself", name=name,
            line=dict(color=color, width=2.5),
            fillcolor=f"rgba({r},{g},{b},0.12)",
            hovertemplate="<b>%{theta}</b><br>%{r:.2f}<extra>" + name + "</extra>",
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True, range=[0, 1],
                showticklabels=False,
                gridcolor="#2a2a3e",
                linecolor="#2a2a3e",
            ),
            angularaxis=dict(
                gridcolor="#2a2a3e",
                linecolor="#2a2a3e",
                tickfont=dict(size=12, color="#ccc"),
            ),
            bgcolor="#0f0f1a",
            domain=dict(x=[0.05, 0.95], y=[0.05, 0.9]),
        ),
        height=480,
        paper_bgcolor="#0f0f1a",
        font=dict(color="#ccc", size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom", y=1.02,
            xanchor="center", x=0.5,
            font=dict(size=13),
        ),
        margin=dict(l=80, r=80, t=80, b=80),
    )
    return fig


def page_player_comparison(all_players: pd.DataFrame, color_map: dict):
    """
    Player Comparison page: select two players and compare them
    side by side with a radar chart and a stat delta table.
    """
    st.markdown("## Player Comparison")
    st.markdown(
        "<div style='color:#888;font-size:13px;margin-bottom:1rem'>"
        "Select two players to compare their archetype profiles, "
        "radar chart, and key stat differences."
        "</div>",
        unsafe_allow_html=True,
    )

    player_names = sorted(all_players["full_name"].unique())
    default1 = player_names.index("LeBron James") if "LeBron James" in player_names else 0
    default2 = player_names.index("Stephen Curry") if "Stephen Curry" in player_names else 1

    col_p1, col_vs, col_p2 = st.columns([5, 1, 5])
    with col_p1:
        name1 = st.selectbox("Player 1", player_names, index=default1, key="p1")
    with col_vs:
        st.markdown(
            "<div style='text-align:center;padding-top:32px;"
            "font-size:18px;font-weight:600;color:#555'>vs</div>",
            unsafe_allow_html=True,
        )
    with col_p2:
        name2 = st.selectbox("Player 2", player_names, index=default2, key="p2")

    if name1 == name2:
        st.info("Select two different players to compare.")
        return

    def get_player_row(name):
        rows = all_players[all_players["full_name"] == name]
        return rows.sort_values("season", ascending=False).iloc[0]

    r1 = get_player_row(name1)
    r2 = get_player_row(name2)

    c1 = color_map.get(r1["archetype_name"], "#3A86FF")
    c2 = color_map.get(r2["archetype_name"], "#E84855")

    # ── archetype badges ──────────────────────────────────────────────────────────
    badge_col1, badge_col2 = st.columns(2)
    for col_ui, row, color, name in [
        (badge_col1, r1, c1, name1),
        (badge_col2, r2, c2, name2),
    ]:
        with col_ui:
            st.markdown(
                f"<div style='text-align:center;padding:16px;"
                f"background:#1e1e2e;border-radius:10px;"
                f"border:1px solid {hex_to_rgba(color,0.4)}'>"
                f"<div style='font-size:18px;font-weight:600;color:#fff'>{name}</div>"
                f"<div class='archetype-badge' "
                f"style='background:{hex_to_rgba(color,0.25)};"
                f"color:{color};border:1px solid {color}'>"
                f"{row['archetype_name']}</div>"
                f"<div style='font-size:12px;color:#555;margin-top:4px'>"
                f"{row['season']} · {int(row['gp'])} GP · {row['min']:.1f} MPG"
                f"</div></div>",
                unsafe_allow_html=True,
            )

    st.markdown("<div class='section-header'>Archetype Radar</div>",
                unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:12px;color:#666;margin-bottom:8px'>"
        "Each axis is normalized 0–1 across all players in the dataset.</div>",
        unsafe_allow_html=True,
    )

    # ── build radar values ────────────────────────────────────────────────────────
    try:
        from config import RADAR_FEATURES
        fm  = load_feature_matrix()
        radar_cols   = [f for f, _ in RADAR_FEATURES]
        radar_labels = [l for _, l in RADAR_FEATURES]

        # normalize each column 0-1 across entire dataset
        fm_norm = fm[radar_cols].copy().astype(np.float64)
        for col in radar_cols:
            mn, mx = fm_norm[col].min(), fm_norm[col].max()
            fm_norm[col] = (fm_norm[col] - mn) / (mx - mn + 1e-9)

        def get_radar_vals(player_id):
            idx = fm[fm["player_id"] == player_id].index
            if len(idx) == 0:
                return [0.0] * len(radar_cols)
            return fm_norm.loc[idx[0], radar_cols].values.tolist()

        v1 = get_radar_vals(int(r1["player_id"]))
        v2 = get_radar_vals(int(r2["player_id"]))

        radar_col, delta_col = st.columns([1.1, 1], gap="medium")

        with radar_col:
            radar_fig = render_radar_chart(v1, v2, name1, name2,
                                           radar_labels, (c1, c2))
            st.plotly_chart(radar_fig, width='stretch',
                            config={"displayModeBar": False})

        with delta_col:
            st.markdown("<div class='section-header'>Stat Comparison</div>",
                        unsafe_allow_html=True)

            COMPARE_STATS = [
                ("pts",         "PTS",      "{:.1f}"),
                ("ts_pct",      "TS%",      "{:.1%}"),
                ("fg3a_per36",  "3PA/36",   "{:.1f}"),
                ("ast_pct",     "AST%",     "{:.1f}"),
                ("dreb_pct",    "DREB%",    "{:.1f}"),
                ("usg_pct",     "USG%",     "{:.1f}"),
                ("blk_per36",   "BLK/36",   "{:.2f}"),
                ("pie",         "PIE",      "{:.3f}"),
                ("off_rating",  "ORTG",     "{:.0f}"),
                ("def_rating",  "DRTG",     "{:.0f}"),
            ]

            # get values from feature_matrix for normalized cols,
            # from all_players for traditional cols
            def get_val(row_ap, row_fm, col, fmt):
                if col in row_ap.index:
                    v = row_ap[col]
                elif row_fm is not None and col in row_fm.index:
                    v = row_fm[col]
                else:
                    return "—"
                try:
                    return fmt.format(float(v))
                except Exception:
                    return "—"

            fm_r1 = fm[fm["player_id"] == int(r1["player_id"])]
            fm_r2 = fm[fm["player_id"] == int(r2["player_id"])]
            fm_r1 = fm_r1.iloc[0] if not fm_r1.empty else None
            fm_r2 = fm_r2.iloc[0] if not fm_r2.empty else None

            rows_html = ""
            for col, label, fmt in COMPARE_STATS:
                v1_str = get_val(r1, fm_r1, col, fmt)
                v2_str = get_val(r2, fm_r2, col, fmt)
                try:
                    v1_f = float(r1[col]) if col in r1.index else (float(fm_r1[col]) if fm_r1 is not None else None)
                    v2_f = float(r2[col]) if col in r2.index else (float(fm_r2[col]) if fm_r2 is not None else None)
                    if v1_f is not None and v2_f is not None:
                        better_1 = "color:#06D6A0;font-weight:600" if v1_f >= v2_f else "color:#aaa"
                        better_2 = "color:#06D6A0;font-weight:600" if v2_f > v1_f else "color:#aaa"
                    else:
                        better_1 = better_2 = "color:#aaa"
                except Exception:
                    better_1 = better_2 = "color:#aaa"

                rows_html += (
                    f"<tr>"
                    f"<td style='{better_1};padding:6px 12px'>{v1_str}</td>"
                    f"<td style='text-align:center;color:#555;font-size:11px;padding:6px 4px'>{label}</td>"
                    f"<td style='{better_2};text-align:right;padding:6px 12px'>{v2_str}</td>"
                    f"</tr>"
                )

            st.markdown(
                f"<table style='width:100%;border-collapse:collapse;"
                f"background:#1e1e2e;border-radius:8px;overflow:hidden'>"
                f"<thead><tr>"
                f"<th style='padding:8px 12px;color:{c1};font-size:13px;font-weight:500'>{{name1_short}}</th>"
                f"<th style='text-align:center;color:#555;font-size:11px'>Stat</th>"
                f"<th style='text-align:right;padding:8px 12px;color:{c2};font-size:13px;font-weight:500'>{{name2_short}}</th>"
                f"</tr></thead>"
                f"<tbody>{rows_html}</tbody>"
                f"</table>".format(
                    name1_short=name1.split()[-1],
                    name2_short=name2.split()[-1],
                ),
                unsafe_allow_html=True,
            )

    except Exception as e:
        st.error(f"Could not build comparison: {e}")
        st.info("Make sure the ML pipeline has been fully run.")


# ─────────────────────────────────────────────
# PAGE 3 — TEAM FIT ANALYZER
# ─────────────────────────────────────────────

# shortened archetype names for the donut legend; hover keeps the full names
DONUT_SHORT_NAMES = {
    "3-and-D Role Player": "3-and-D",
    "Perimeter Reserve":   "Perimeter Res.",
    "Playmaking Guard":    "Play. Guard",
    "Playmaking Star":     "Play. Star",
    "Two-Way Defender":    "Two-Way Def.",
    "Scoring Wing":        "Scor. Wing",
    "Versatile Big":       "Vers. Big",
    "Rim Anchor":          "Rim Anchor",
}


def render_donut_chart(roster: pd.DataFrame, archetypes: list,
                       color_map: dict) -> go.Figure:
    """Donut chart showing current roster archetype breakdown.

    No text is drawn on the slices themselves — all label info lives in a
    right-side legend ("Short Name (pct%)"), which permanently avoids the
    cutoff/overlap issues that on-slice labels cause for crowded rosters.
    Hover shows the full archetype name and player count; the center hole
    shows the total roster size.
    """
    cts = roster["archetype_name"].value_counts()

    # only include archetypes actually on the roster — keeps the legend uncluttered
    present = [a for a in archetypes if cts.get(a, 0) > 0]
    values  = [cts.get(a, 0) for a in present]
    colors  = [color_map.get(a, "#888888") for a in present]

    total = sum(values) or 1
    # legend entry = short name + percentage; hover keeps the full archetype name
    legend_labels = [
        f"{DONUT_SHORT_NAMES.get(a, a)} ({v / total * 100:.0f}%)"
        for a, v in zip(present, values)
    ]

    fig = go.Figure(go.Pie(
        labels=legend_labels,    # short name + pct drives the legend
        values=values,
        hovertext=present,       # full names drive the hover tooltip
        sort=False,
        hole=0.58,
        marker=dict(colors=colors, line=dict(color="#0f0f1a", width=2)),
        textinfo="none",         # no on-slice text -> no cutoff or overlap, ever
        hovertemplate="<b>%{hovertext}</b><br>%{value} players (%{percent})<extra></extra>",
    ))
    fig.update_layout(
        height=300,
        plot_bgcolor="#0f0f1a",
        paper_bgcolor="#0f0f1a",
        font=dict(color="#ccc", size=11),
        showlegend=True,
        legend=dict(
            orientation="v",
            x=1.0, y=0.5,
            xanchor="left", yanchor="middle",
            font=dict(size=11, color="#ccc"),
        ),
        margin=dict(l=20, r=160, t=20, b=20),
        annotations=[dict(
            text=f"<b>{len(roster)}</b><br><span style='font-size:10px'>players</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=15, color="#fff"),
        )],
    )
    return fig


def render_gap_chart(gap: dict, color_map: dict) -> go.Figure:
    """Horizontal bar chart showing archetype gap per role."""
    gap_df = pd.DataFrame({
        "archetype": list(gap.keys()),
        "gap":       list(gap.values()),
    }).sort_values("gap", ascending=True)

    # highlight bars where gap is meaningful (>0.05)
    bar_colors = [
        color_map.get(a, "#888888") if g > 0.05 else "rgba(255,255,255,0.1)"
        for a, g in zip(gap_df["archetype"], gap_df["gap"])
    ]

    fig = go.Figure(go.Bar(
        y=gap_df["archetype"],
        x=gap_df["gap"],
        orientation="h",
        marker=dict(color=bar_colors, opacity=0.85),
        text=[f"+{v:.2f}" if v > 0.005 else "balanced" for v in gap_df["gap"]],
        textposition="outside",
        textfont=dict(size=11, color="#ccc"),
        hovertemplate="<b>%{y}</b><br>Gap: %{x:.3f}<extra></extra>",
    ))

    fig.update_layout(
        height=max(180, len(gap_df) * 42),
        plot_bgcolor="#0f0f1a",
        paper_bgcolor="#0f0f1a",
        font=dict(color="#ccc", size=11),
        margin=dict(l=10, r=60, t=10, b=20),
        xaxis=dict(
            range=[0, max(gap_df["gap"].max() * 1.4, 0.1)],
            showgrid=True, gridcolor="#1e1e2e",
            zeroline=False, showticklabels=False,
        ),
        yaxis=dict(showgrid=False, zeroline=False, automargin=True),
    )
    return fig


def render_fit_bar_chart(ranked: pd.DataFrame, color_map: dict) -> go.Figure:
    """Horizontal bar chart of top fit candidates by fit score."""
    top = ranked.head(10).iloc[::-1]  # reverse so highest is at top
    colors = [color_map.get(a, "#888888") for a in top["archetype_name"]]

    fig = go.Figure(go.Bar(
        y=top["full_name"],
        x=top["fit_score"],
        orientation="h",
        marker=dict(color=colors, opacity=0.85),
        text=[f"{s:.0f}" for s in top["fit_score"]],
        textposition="outside",
        textfont=dict(size=11, color="#ccc"),
        customdata=top[["archetype_name", "pts", "ast", "reb", "ts_pct"]].values,
        hovertemplate=(
            "<b>%{y}</b><br>"
            "%{customdata[0]}<br>"
            "Fit Score: %{x:.1f}<br>"
            "PTS %{customdata[1]:.1f}  "
            "AST %{customdata[2]:.1f}  "
            "REB %{customdata[3]:.1f}  "
            "TS% %{customdata[4]:.1%}"
            "<extra></extra>"
        ),
    ))
    fig.update_layout(
        height=max(300, len(top) * 38),
        plot_bgcolor="#0f0f1a",
        paper_bgcolor="#0f0f1a",
        font=dict(color="#ccc", size=11),
        margin=dict(l=10, r=60, t=10, b=20),
        xaxis=dict(
            range=[0, 115],
            showgrid=True, gridcolor="#1e1e2e",
            zeroline=False, showticklabels=False,
            title="Fit Score (0–100)",
        ),
        yaxis=dict(showgrid=False, zeroline=False, automargin=True),
    )
    return fig


def page_team_fit(color_map: dict):
    """Render the Team Fit Analyzer page: roster breakdown, gap chart, ranked candidates."""
    # ── import fit scoring module ────────────────────────────────────────────────
    try:
        from ml.fit_score import compute_fit, get_all_teams, get_all_archetypes
    except ImportError:
        st.error("Could not import ml/fit_score.py — make sure Day 6 has been run.")
        return

    st.markdown("## Team Fit Analyzer")
    st.markdown(
        "<div style='color:#888;font-size:13px;margin-bottom:1rem'>"
        "Select a team to see their roster archetype breakdown and "
        "surface the best available player fits for their missing roles."
        "</div>",
        unsafe_allow_html=True,
    )

    # ── load teams ───────────────────────────────────────────────────────────────
    teams_df = get_all_teams()
    if teams_df.empty:
        st.warning("No teams found in database. Run Day 2 to populate the teams table.")
        return

    archetypes = get_all_archetypes()

    # ── controls row ─────────────────────────────────────────────────────────────
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 1, 1])

    with ctrl_col1:
        team_options = dict(zip(teams_df["full_name"], teams_df["abbreviation"]))
        selected_team_name = st.selectbox("Select a team", list(team_options.keys()))
        selected_team_id   = team_options[selected_team_name]

    with ctrl_col2:
        min_mpg = st.slider("Min MPG", min_value=5, max_value=30, value=15,
                            help="Minimum minutes per game for candidates")

    with ctrl_col3:
        min_gp = st.slider("Min GP", min_value=5, max_value=41, value=20,
                           help="Minimum games played for candidates")

    # ── run fit scoring ──────────────────────────────────────────────────────────
    with st.spinner(f"Analyzing fit candidates for {selected_team_name}..."):
        result = compute_fit(
            team_id=selected_team_id,
            min_mpg=float(min_mpg),
            min_gp=min_gp,
            top_n=15,
        )

    roster = result["roster"]
    gap    = result["gap"]
    ranked = result["ranked"]

    if roster.empty:
        st.warning(f"No roster data found for {selected_team_name}.")
        return

    # ── roster + gap section ─────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Roster Breakdown</div>",
                unsafe_allow_html=True)

    donut_col, gap_col, roster_col = st.columns([1.1, 1.2, 1.7], gap="medium")

    with donut_col:
        st.markdown(
            "<div style='font-size:12px;color:#666;margin-bottom:6px'>"
            "Archetype distribution</div>",
            unsafe_allow_html=True,
        )
        donut_fig = render_donut_chart(roster, archetypes, color_map)
        st.plotly_chart(donut_fig, width='stretch',
                        config={"displayModeBar": False})

    with gap_col:
        st.markdown(
            "<div style='font-size:12px;color:#666;margin-bottom:6px'>"
            "Role gaps (higher = more needed)</div>",
            unsafe_allow_html=True,
        )
        if gap:
            gap_fig = render_gap_chart(gap, color_map)
            st.plotly_chart(gap_fig, width='stretch',
                            config={"displayModeBar": False})

    with roster_col:
        st.markdown(
            "<div style='font-size:12px;color:#666;margin-bottom:6px'>"
            "Current roster</div>",
            unsafe_allow_html=True,
        )
        roster_display = roster[
            ["full_name", "archetype_name", "pts", "ast", "reb", "ts_pct"]
        ].copy()
        roster_display.columns = ["Player", "Archetype", "PTS", "AST", "REB", "TS%"]

        # color-code archetype column
        def style_archetype(val):
            """Return CSS for color-coded archetype cell in a DataFrame."""
            color = color_map.get(val, "#888")
            return (
                f"background-color: {hex_to_rgba(color, 0.2)};"
                f"color: {color};"
                f"border-radius: 4px;"
                f"padding: 2px 6px;"
                f"font-size: 12px;"
            )

        styled = (
            roster_display
            .style
            .map(style_archetype, subset=["Archetype"])
            .format({"PTS": "{:.1f}", "AST": "{:.1f}",
                     "REB": "{:.1f}", "TS%": "{:.1%}"})
            .hide(axis="index")
        )
        st.dataframe(styled, width='stretch', height=min(300, len(roster)*38+40))

    # ── top fit candidates ───────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Top Fit Candidates</div>",
                unsafe_allow_html=True)

    if ranked.empty:
        st.info("No candidates found with the current filters — try loosening Min MPG or Min GP.")
        return

    # identify the most needed archetype
    if gap:
        top_needed = max(gap, key=gap.get)
        top_gap    = gap[top_needed]
        if top_gap > 0.05:
            top_color = color_map.get(top_needed, "#888")
            st.markdown(
                f"<div style='font-size:13px;margin-bottom:12px'>"
                f"Biggest need: "
                f"<span style='color:{top_color};font-weight:500'>{top_needed}</span>"
                f" — {top_gap:.0%} below ideal roster balance"
                f"</div>",
                unsafe_allow_html=True,
            )

    # ── archetype filter ─────────────────────────────────────────────────────────
    filter_options = ["All archetypes"] + archetypes
    selected_filter = st.selectbox(
        "Filter by archetype",
        filter_options,
        label_visibility="collapsed",
    )

    filtered = (
        ranked if selected_filter == "All archetypes"
        else ranked[ranked["archetype_name"] == selected_filter]
    )

    if filtered.empty:
        st.info(f"No candidates found for archetype: {selected_filter}")
        return

    # ── fit score bar chart ──────────────────────────────────────────────────────
    fit_bar_col, table_col = st.columns([1, 1.4], gap="medium")

    with fit_bar_col:
        st.markdown(
            "<div style='font-size:12px;color:#666;margin-bottom:6px'>"
            "Fit score (0–100)</div>",
            unsafe_allow_html=True,
        )
        fit_fig = render_fit_bar_chart(filtered, color_map)
        st.plotly_chart(fit_fig, width='stretch',
                        config={"displayModeBar": False})

    with table_col:
        st.markdown(
            "<div style='font-size:12px;color:#666;margin-bottom:6px'>"
            "Full stats for top candidates</div>",
            unsafe_allow_html=True,
        )
        table_display = filtered[[
            "full_name", "archetype_name", "fit_score",
            "pts", "ast", "reb", "ts_pct", "usg_pct", "pie"
        ]].copy()
        table_display.columns = [
            "Player", "Archetype", "Fit", "PTS", "AST",
            "REB", "TS%", "USG%", "PIE"
        ]

        styled_table = (
            table_display
            .style
            .map(style_archetype, subset=["Archetype"])
            .format({
                "Fit":  "{:.0f}",
                "PTS":  "{:.1f}", "AST": "{:.1f}", "REB": "{:.1f}",
                "TS%":  "{:.1%}", "USG%": "{:.1f}", "PIE": "{:.3f}",
            })
            .background_gradient(subset=["Fit"], cmap="Blues")
            .hide(axis="index")
        )
        st.dataframe(styled_table, width='stretch',
                     height=min(400, len(filtered)*38+40))

    # ── insight summary ──────────────────────────────────────────────────────────
    if not filtered.empty:
        top_fit = filtered.iloc[0]
        top_color = color_map.get(top_fit["archetype_name"], "#888")
        st.markdown(
            f"<div style='margin-top:1rem;padding:14px 18px;"
            f"background:{hex_to_rgba(top_color, 0.12)};"
            f"border:1px solid {hex_to_rgba(top_color, 0.35)};"
            f"border-radius:10px;font-size:13px'>"
            f"<b style='color:{top_color}'>{top_fit['full_name']}</b> "
            f"is the top fit for {selected_team_name} — a "
            f"<span style='color:{top_color}'>{top_fit['archetype_name']}</span> "
            f"with a fit score of <b>{top_fit['fit_score']:.0f}/100</b>, "
            f"{top_fit['pts']:.1f} PPG, {top_fit['ast']:.1f} APG, "
            f"and {top_fit['ts_pct']:.1%} TS%."
            f"</div>",
            unsafe_allow_html=True,
        )



# ─────────────────────────────────────────────
# PAGE 3 — LEAGUE OVERVIEW
# ─────────────────────────────────────────────

def page_league_overview(all_players: pd.DataFrame, color_map: dict):
    """League Overview: archetype breakdown, top players per archetype, stat profiles."""
    st.markdown("## League Overview")
    st.markdown(
        "<div style='color:#888;font-size:13px;margin-bottom:1rem'>"
        "A breakdown of the current NBA player landscape by archetype — "
        "who dominates each role and how archetypes compare statistically."
        "</div>",
        unsafe_allow_html=True,
    )

    # use most recent season only
    latest_season = all_players["season"].max()
    current = all_players[all_players["season"] == latest_season].copy()

    st.markdown(
        f"<div style='font-size:12px;color:#555;margin-bottom:1rem'>Showing {latest_season} season · {len(current)} qualified players</div>",
        unsafe_allow_html=True,
    )

    # ── archetype distribution donut ──────────────────────────────────────────
    st.markdown("<div class='section-header'>Archetype Distribution</div>", unsafe_allow_html=True)

    arch_counts = current["archetype_name"].value_counts().reset_index()
    arch_counts.columns = ["archetype", "count"]
    colors = [color_map.get(a, "#888") for a in arch_counts["archetype"]]

    dist_col, info_col = st.columns([1, 1.5], gap="medium")

    with dist_col:
        fig_donut = go.Figure(go.Pie(
            labels=arch_counts["archetype"],
            values=arch_counts["count"],
            hole=0.55,
            marker=dict(colors=colors, line=dict(color="#0f0f1a", width=2)),
            textinfo="label+percent",
            textfont=dict(size=11, color="#fff"),
            hovertemplate="<b>%{label}</b><br>%{value} players (%{percent})<extra></extra>",
        ))
        fig_donut.update_layout(
            height=320,
            plot_bgcolor="#0f0f1a", paper_bgcolor="#0f0f1a",
            font=dict(color="#ccc"), showlegend=False,
            margin=dict(l=10, r=10, t=10, b=10),
            annotations=[dict(
                text=f"<b>{len(current)}</b><br>players",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=14, color="#fff"),
            )],
        )
        st.plotly_chart(fig_donut, width='stretch', config={"displayModeBar": False})

    with info_col:
        st.markdown("<div style='font-size:12px;color:#666;margin-bottom:8px'>Players per archetype</div>", unsafe_allow_html=True)
        for _, row in arch_counts.iterrows():
            color = color_map.get(row["archetype"], "#888")
            pct = row["count"] / len(current) * 100
            bar_w = int(pct * 3)
            st.markdown(
                f"<div style='margin-bottom:8px'>"
                f"<div style='display:flex;justify-content:space-between;margin-bottom:3px'>"
                f"<span style='color:{color};font-size:13px'>{row['archetype']}</span>"
                f"<span style='color:#555;font-size:12px'>{row['count']} players</span>"
                f"</div>"
                f"<div style='background:#1e1e2e;border-radius:4px;height:6px'>"
                f"<div style='background:{color};width:{pct:.0f}%;height:6px;border-radius:4px'></div>"
                f"</div></div>",
                unsafe_allow_html=True,
            )

    # ── top players per archetype ─────────────────────────────────────────────
    st.markdown("<div class='section-header'>Top Players by Archetype</div>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:12px;color:#666;margin-bottom:12px'>Top 5 per archetype ranked by PIE (player impact estimate)</div>",
        unsafe_allow_html=True,
    )

    archetypes_sorted = arch_counts["archetype"].tolist()
    cols_per_row = 4
    for i in range(0, len(archetypes_sorted), cols_per_row):
        row_archs = archetypes_sorted[i:i+cols_per_row]
        cols = st.columns(len(row_archs), gap="small")
        for col_ui, arch in zip(cols, row_archs):
            color = color_map.get(arch, "#888")
            top5 = (
                current[current["archetype_name"] == arch]
                .sort_values("pie", ascending=False)
                .head(5)
            )
            with col_ui:
                st.markdown(
                    f"<div style='background:#1e1e2e;border-radius:8px;"
                    f"border:1px solid {hex_to_rgba(color,0.3)};padding:12px;height:200px'>"
                    f"<div style='color:{color};font-size:12px;font-weight:500;"
                    f"margin-bottom:8px;border-bottom:1px solid {hex_to_rgba(color,0.2)};padding-bottom:6px'>"
                    f"{arch}</div>"
                    + "".join(
                        f"<div style='font-size:12px;color:#ccc;padding:3px 0;"
                        f"display:flex;justify-content:space-between'>"
                        f"<span>{r['full_name'].split()[-1]}</span>"
                        f"<span style='color:#555'>{r['pts']:.0f}p {r['ast']:.0f}a</span>"
                        f"</div>"
                        for _, r in top5.iterrows()
                    )
                    + "</div>",
                    unsafe_allow_html=True,
                )

    # ── archetype stat comparison radar ──────────────────────────────────────
    st.markdown("<div class='section-header'>Archetype Stat Profiles</div>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:12px;color:#666;margin-bottom:8px'>"
        "Average normalized stats per archetype — shows how each role differs statistically."
        "</div>",
        unsafe_allow_html=True,
    )

    try:
        fm = load_feature_matrix()
        from config import RADAR_FEATURES
        radar_cols   = [f for f, _ in RADAR_FEATURES]
        radar_labels = [l for _, l in RADAR_FEATURES]

        # get latest season from feature matrix
        fm_latest = fm[fm["season"] == latest_season]
        fm_norm = fm_latest[radar_cols].copy().astype(np.float64)
        for col in radar_cols:
            mn, mx = fm[col].min(), fm[col].max()
            fm_norm[col] = (fm_norm[col] - mn) / (mx - mn + 1e-9)

        # merge archetype names
        fm_latest = fm_latest.copy()
        arch_map = all_players[all_players["season"] == latest_season][["player_id","archetype_name"]].drop_duplicates("player_id")
        fm_latest = fm_latest.merge(arch_map, on="player_id", how="left")
        fm_norm["archetype_name"] = fm_latest["archetype_name"].values

        arch_means = fm_norm.groupby("archetype_name")[radar_cols].mean()

        fig_radar = go.Figure()
        theta = radar_labels + [radar_labels[0]]
        for arch, row_r in arch_means.iterrows():
            color = color_map.get(arch, "#888")
            r, g, b = int(color[1:3],16), int(color[3:5],16), int(color[5:7],16)
            vals = row_r[radar_cols].tolist() + [row_r[radar_cols[0]]]
            fig_radar.add_trace(go.Scatterpolar(
                r=vals, theta=theta, fill="toself", name=arch,
                line=dict(color=color, width=2),
                fillcolor=f"rgba({r},{g},{b},0.08)",
                hovertemplate="<b>%{theta}</b><br>%{r:.2f}<extra>" + arch + "</extra>",
            ))

        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0,1], showticklabels=False, gridcolor="#2a2a3e"),
                angularaxis=dict(gridcolor="#2a2a3e", tickfont=dict(size=12)),
                bgcolor="#0f0f1a",
                domain=dict(x=[0.05, 0.95], y=[0.05, 0.9]),
            ),
            height=520,
            paper_bgcolor="#0f0f1a",
            font=dict(color="#ccc", size=11),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            margin=dict(l=80, r=80, t=80, b=80),
        )
        st.plotly_chart(fig_radar, width='stretch', config={"displayModeBar": False})
    except Exception as e:
        st.error(f"Could not build radar: {e}")


# ─────────────────────────────────────────────
# PAGE 4 — SEASON TRENDS
# ─────────────────────────────────────────────

def page_season_trends(all_players: pd.DataFrame, color_map: dict):
    """Season Trends: select a player, see how their stats evolved across seasons."""
    st.markdown("## Season Trends")
    st.markdown(
        "<div style='color:#888;font-size:13px;margin-bottom:1rem'>"
        "Track how a player's stats and archetype have changed across the last 3 seasons."
        "</div>",
        unsafe_allow_html=True,
    )

    # only show players with 2+ seasons
    season_counts = all_players.groupby("player_id")["season"].nunique()
    multi_season_ids = season_counts[season_counts >= 2].index
    multi_players = all_players[all_players["player_id"].isin(multi_season_ids)]
    player_names = sorted(multi_players["full_name"].unique())

    if not player_names:
        st.info("No players with multiple seasons found.")
        return

    default_idx = player_names.index("LeBron James") if "LeBron James" in player_names else 0
    selected = st.selectbox("Select a player", player_names, index=default_idx, key="trends_player")

    player_data = all_players[all_players["full_name"] == selected].sort_values("season")
    if player_data.empty:
        return

    color = color_map.get(player_data.iloc[-1]["archetype_name"], "#3A86FF")

    # ── archetype journey ─────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Archetype Journey</div>", unsafe_allow_html=True)
    arch_cols = st.columns(len(player_data))
    for col_ui, (_, row) in zip(arch_cols, player_data.iterrows()):
        arch_color = color_map.get(row["archetype_name"], "#888")
        with col_ui:
            st.markdown(
                f"<div style='text-align:center;padding:14px;background:#1e1e2e;"
                f"border-radius:8px;border:1px solid {hex_to_rgba(arch_color,0.4)}'>"
                f"<div style='font-size:13px;color:#555'>{row['season']}</div>"
                f"<div style='font-size:14px;font-weight:500;color:{arch_color};margin-top:6px'>"
                f"{row['archetype_name']}</div>"
                f"<div style='font-size:12px;color:#555;margin-top:4px'>"
                f"{int(row['gp'])} GP · {row['min']:.1f} MPG</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    # ── trend line charts ─────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Statistical Trends</div>", unsafe_allow_html=True)

    TREND_STATS = [
        ("pts",        "Points",         "PTS/G"),
        ("ast",        "Assists",         "AST/G"),
        ("reb",        "Rebounds",        "REB/G"),
        ("ts_pct",     "True Shooting",   "TS%"),
        ("usg_pct",    "Usage Rate",      "USG%"),
        ("net_rating", "Net Rating",      "NET RTG"),
    ]

    seasons = player_data["season"].tolist()
    r, g, b = int(color[1:3],16), int(color[3:5],16), int(color[5:7],16)

    col1, col2 = st.columns(2, gap="medium")
    for i, (stat, title, ylabel) in enumerate(TREND_STATS):
        vals = player_data[stat].tolist() if stat in player_data.columns else []
        if not vals:
            continue
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=seasons, y=vals, mode="lines+markers+text",
            text=[f"{v:.1f}" if stat != "ts_pct" else f"{v:.1%}" for v in vals],
            textposition="top center",
            cliponaxis=False,
            textfont=dict(size=12, color="#fff"),
            line=dict(color=color, width=2.5),
            marker=dict(size=10, color=color,
                        line=dict(color="white", width=2)),
            fill="tozeroy",
            fillcolor=f"rgba({r},{g},{b},0.08)",
        ))
        # headroom so the "top center" labels never clip at the top of the chart
        vmax, vmin = max(vals), min(vals)
        pad = (vmax - vmin) * 0.25 if vmax != vmin else (abs(vmax) * 0.25 or 1)
        fig.update_layout(
            title=dict(text=title, font=dict(size=13, color="#ccc"), x=0.02),
            height=210,
            plot_bgcolor="#0f0f1a", paper_bgcolor="#0f0f1a",
            font=dict(color="#ccc", size=11),
            margin=dict(l=50, r=55, t=50, b=35),
            xaxis=dict(showgrid=False, zeroline=False, tickvals=seasons,
                       range=[-0.6, len(seasons) - 0.4]),
            yaxis=dict(showgrid=True, gridcolor="#1e1e2e", zeroline=False,
                       range=[min(0, vmin - pad), vmax + pad]),
            showlegend=False,
        )
        target_col = col1 if i % 2 == 0 else col2
        with target_col:
            st.plotly_chart(fig, width='stretch', config={"displayModeBar": False})

    # ── season comparison table ───────────────────────────────────────────────
    st.markdown("<div class='section-header'>Full Season Comparison</div>", unsafe_allow_html=True)
    display_cols = ["season","pts","reb","ast","stl","blk","fg3_pct","ts_pct","usg_pct","net_rating","pie"]
    avail = [c for c in display_cols if c in player_data.columns]
    table = player_data[avail].set_index("season")
    table.columns = ["PTS","REB","AST","STL","BLK","3P%","TS%","USG%","NET RTG","PIE"][:len(avail)-1]
    st.dataframe(
        table.style.format({
            "PTS":"{:.1f}","REB":"{:.1f}","AST":"{:.1f}",
            "STL":"{:.1f}","BLK":"{:.1f}",
            "3P%":"{:.1%}","TS%":"{:.1%}",
            "USG%":"{:.1f}","NET RTG":"{:+.1f}","PIE":"{:.3f}",
        }),
        width='stretch',
    )

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    """App entry point — loads data, builds color map, routes to the correct page."""
    # load data
    try:
        all_players = load_all_players()
    except Exception as e:
        st.error(f"Could not load player data from database: {e}")
        st.info("Make sure you've run Days 2–6 before launching the dashboard.")
        return

    if all_players.empty:
        st.warning("No player data found in the database. Run Days 2–6 first.")
        return

    color_map = build_color_map(all_players)

    # navigation
    page = render_sidebar()

    if page == "Player Profile":
        page_player_profile(all_players, color_map)
    elif page == "Player Comparison":
        page_player_comparison(all_players, color_map)
    elif page == "League Overview":
        page_league_overview(all_players, color_map)
    elif page == "Season Trends":
        page_season_trends(all_players, color_map)
    elif page == "Team Fit Analyzer":
        page_team_fit(color_map)


if __name__ == "__main__":
    main()
