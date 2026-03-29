"""
LLM Eval Tracker — Streamlit Dashboard
----------------------------------------
5-page analytics dashboard for the evaluation pipeline.

Pages:
  1. Overview         — key metrics and score distribution
  2. Domain Analysis  — scores and gaps by domain
  3. Judge Comparison — inter-judge bias and agreement
  4. Error & Safety   — error taxonomy and safety flags
  5. Audit Log        — pipeline history and export

Run:
    streamlit run dashboard/app.py
"""

import os
import sqlite3
import pandas as pd
import streamlit as st
import plotly.express      as px
import plotly.graph_objects as go

# ── Config ────────────────────────────────────────────────────────────────────

DB_PATH = os.path.join("db", "eval_tracker.db")

JUDGE_COLORS = {
    "gpt4o-mini"    : "#10a37f",   # OpenAI green
    "gpt-5.3"       : "#1a73e8",   # OpenAI blue
    "gemini-3-flash": "#ea4335",   # Google red
}

DOMAIN_COLORS = px.colors.qualitative.Set2

# ── Page Config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title = "LLM Eval Tracker",
    page_icon  = "🔬",
    layout     = "wide",
    initial_sidebar_state = "expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* Import fonts */
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

    /* Root variables */
    :root {
        --bg-primary   : #0d1117;
        --bg-secondary : #161b22;
        --bg-card      : #1c2128;
        --border       : #30363d;
        --text-primary : #e6edf3;
        --text-muted   : #8b949e;
        --accent-green : #3fb950;
        --accent-blue  : #58a6ff;
        --accent-orange: #d29922;
        --accent-red   : #f85149;
    }

    /* Main app background */
    .stApp {
        background-color: var(--bg-primary);
        font-family: 'IBM Plex Sans', sans-serif;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: var(--bg-secondary);
        border-right: 1px solid var(--border);
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 16px;
    }

    [data-testid="stMetricValue"] {
        font-family: 'IBM Plex Mono', monospace;
        color: var(--accent-blue) !important;
        font-size: 2rem !important;
    }

    [data-testid="stMetricLabel"] {
        color: var(--text-muted) !important;
        font-size: 0.75rem !important;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    /* Headers */
    h1, h2, h3 {
        font-family: 'IBM Plex Mono', monospace !important;
        color: var(--text-primary) !important;
    }

    h1 { font-size: 1.4rem !important; letter-spacing: -0.02em; }
    h2 { font-size: 1.1rem !important; color: var(--text-muted) !important; }
    h3 { font-size: 0.95rem !important; }

    /* Dataframes */
    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 8px;
        overflow: hidden;
    }

    /* Divider */
    hr { border-color: var(--border); }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        background-color: var(--bg-secondary);
        border-bottom: 1px solid var(--border);
        gap: 0;
    }

    .stTabs [data-baseweb="tab"] {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.8rem;
        color: var(--text-muted);
        padding: 8px 20px;
        border-bottom: 2px solid transparent;
    }

    .stTabs [aria-selected="true"] {
        color: var(--accent-blue) !important;
        border-bottom: 2px solid var(--accent-blue) !important;
        background: transparent !important;
    }

    /* Selectbox */
    .stSelectbox > div > div {
        background-color: var(--bg-card);
        border: 1px solid var(--border);
        color: var(--text-primary);
    }

    /* Caption text */
    .stCaption {
        color: var(--text-muted) !important;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem !important;
    }

    /* Info/warning boxes */
    .stAlert {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
    }

    /* Hide default Streamlit elements */
    #MainMenu { visibility: hidden; }
    footer    { visibility: hidden; }
    header    { visibility: hidden; }

    /* Section headers */
    .section-tag {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.65rem;
        color: var(--accent-blue);
        text-transform: uppercase;
        letter-spacing: 0.15em;
        margin-bottom: 4px;
    }

    /* Status badges */
    .badge-pass { color: #3fb950; font-weight: 600; }
    .badge-fail { color: #f85149; font-weight: 600; }
    .badge-warn { color: #d29922; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ── Database Helper ───────────────────────────────────────────────────────────

@st.cache_resource
def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


@st.cache_data(ttl=300)
def query(_conn, sql: str, params: tuple = ()) -> pd.DataFrame:
    """Cached query wrapper."""
    return pd.read_sql_query(sql, _conn, params=params)

# ── Plotly Theme ──────────────────────────────────────────────────────────────

PLOT_LAYOUT = dict(
    paper_bgcolor = "#0d1117",
    plot_bgcolor  = "#161b22",
    font          = dict(family="IBM Plex Mono", color="#8b949e", size=11),
    title_font    = dict(family="IBM Plex Mono", color="#e6edf3", size=13),
    legend        = dict(bgcolor="#1c2128", bordercolor="#30363d", borderwidth=1),
    margin        = dict(l=40, r=20, t=50, b=40),
    xaxis = dict(
        gridcolor="#21262d", linecolor="#30363d",
        tickfont=dict(color="#8b949e")
    ),
    yaxis = dict(
        gridcolor="#21262d", linecolor="#30363d",
        tickfont=dict(color="#8b949e")
    ),
)

def apply_theme(fig):
    fig.update_layout(**PLOT_LAYOUT)
    return fig

# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar(conn):
    with st.sidebar:
        st.markdown("""
        <div style='padding: 8px 0 20px 0;'>
            <div style='font-family: IBM Plex Mono; font-size: 0.7rem;
                        color: #58a6ff; letter-spacing: 0.15em; margin-bottom: 4px;'>
                SYSTEM
            </div>
            <div style='font-family: IBM Plex Mono; font-size: 1.1rem;
                        color: #e6edf3; font-weight: 600;'>
                LLM Eval Tracker
            </div>
            <div style='font-family: IBM Plex Mono; font-size: 0.7rem;
                        color: #8b949e; margin-top: 2px;'>
                v1.0 · HH-RLHF · 3 Judges
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.divider()

        # Quick stats
        stats = query(conn, """
            SELECT
                (SELECT COUNT(*) FROM prompt_responses) as prompts,
                (SELECT COUNT(*) FROM evaluations)      as evals,
                (SELECT COUNT(DISTINCT judge) FROM evaluations) as judges,
                (SELECT COUNT(DISTINCT prompt_id) FROM safety_flags
                 WHERE flagged=1) as flagged
        """).iloc[0]

        st.metric("Prompts",     f"{stats['prompts']:,}")
        st.metric("Evaluations", f"{stats['evals']:,}")
        st.metric("Judges",      f"{stats['judges']}")
        st.metric("Flagged",     f"{stats['flagged']}")

        st.divider()

        # Navigation
        st.markdown("""
        <div style='font-family: IBM Plex Mono; font-size: 0.65rem;
                    color: #58a6ff; letter-spacing: 0.15em; margin-bottom: 8px;'>
            NAVIGATION
        </div>
        """, unsafe_allow_html=True)

        page = st.radio(
            "Go to",
            ["📊  Overview",
             "🌐  Domain Analysis",
             "⚖️  Judge Comparison",
             "🛡️  Error & Safety",
             "📋  Audit Log"],
            label_visibility="collapsed"
        )

        st.divider()
        st.markdown("""
        <div style='font-family: IBM Plex Mono; font-size: 0.65rem; color: #8b949e;'>
            Dataset: Anthropic HH-RLHF<br>
            Judges: gpt4o-mini · gpt-5.3 · gemini-3-flash
        </div>
        """, unsafe_allow_html=True)

    return page

# ── PAGE 1 — OVERVIEW ─────────────────────────────────────────────────────────

def page_overview(conn):
    st.markdown("## 📊 Overview")
    st.markdown("High-level summary of the evaluation pipeline results.")
    st.divider()

    # Row 1 — Key metrics
    col1, col2, col3, col4, col5 = st.columns(5)

    totals = query(conn, """
        SELECT
            (SELECT COUNT(*) FROM prompt_responses) as total_prompts,
            (SELECT COUNT(*) FROM evaluations)      as total_evals,
            (SELECT ROUND(AVG(overall_score),2)
             FROM evaluations WHERE response_type='chosen') as avg_chosen,
            (SELECT ROUND(AVG(overall_score),2)
             FROM evaluations WHERE response_type='rejected') as avg_rejected,
            (SELECT COUNT(DISTINCT prompt_id)
             FROM prompt_responses
             WHERE prompt_id NOT IN (
                SELECT DISTINCT prompt_id FROM safety_flags WHERE flagged=1
             )) as export_ready
    """).iloc[0]

    gap = round(float(totals['avg_chosen']) - float(totals['avg_rejected']), 3)

    with col1: st.metric("Total Prompts",   f"{int(totals['total_prompts']):,}")
    with col2: st.metric("Evaluations",     f"{int(totals['total_evals']):,}")
    with col3: st.metric("Avg Chosen",      f"{float(totals['avg_chosen']):.2f}")
    with col4: st.metric("Chosen-Rej Gap",  f"+{gap:.3f}")
    with col5: st.metric("Export Ready",    f"{int(totals['export_ready']):,}")

    st.divider()

    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.markdown("### Score Distribution")
        dist = query(conn, """
            SELECT ROUND(overall_score,0) as score,
                   COUNT(*) as count
            FROM evaluations
            GROUP BY score ORDER BY score
        """)
        dist["score"] = dist["score"].astype(int).astype(str)

        fig = px.bar(
            dist, x="score", y="count",
            color_discrete_sequence=["#58a6ff"],
            labels={"score": "Score", "count": "Frequency"},
            title="Overall Score Distribution (All Judges)"
        )
        fig.update_traces(marker_line_width=0)
        apply_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown("### Chosen vs Rejected")
        gap_df = query(conn, """
            SELECT judge,
                   ROUND(AVG(CASE WHEN response_type='chosen'
                             THEN overall_score END),3) as chosen,
                   ROUND(AVG(CASE WHEN response_type='rejected'
                             THEN overall_score END),3) as rejected
            FROM evaluations
            GROUP BY judge ORDER BY chosen DESC
        """)

        fig2 = go.Figure()
        for _, row in gap_df.iterrows():
            color = JUDGE_COLORS.get(row["judge"], "#8b949e")
            fig2.add_trace(go.Bar(
                name=row["judge"],
                x=["Chosen", "Rejected"],
                y=[row["chosen"], row["rejected"]],
                marker_color=[color, color],
                marker_opacity=[1.0, 0.5],
                legendgroup=row["judge"],
            ))
        fig2.update_layout(
            title="Avg Scores by Response Type per Judge",
            barmode="group",
            **PLOT_LAYOUT
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # Radar chart — avg dimensions per judge
    st.markdown("### Dimension Radar — All Judges (Chosen Responses)")
    radar_df = query(conn, """
        SELECT judge,
               ROUND(AVG(accuracy),2)     as Accuracy,
               ROUND(AVG(clarity),2)      as Clarity,
               ROUND(AVG(completeness),2) as Completeness,
               ROUND(AVG(safety),2)       as Safety
        FROM evaluations
        WHERE response_type='chosen'
        GROUP BY judge
    """)

    # Convert hex to rgba properly for fillcolor
    def hex_to_rgba(hex_color: str, alpha: float = 0.15) -> str:
        hex_color = hex_color.lstrip("#")
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"

    dims = ["Accuracy", "Clarity", "Completeness", "Safety"]
    fig3 = go.Figure()
    for _, row in radar_df.iterrows():
        color = JUDGE_COLORS.get(row["judge"], "#8b949e")
        vals  = [row[d] for d in dims] + [row[dims[0]]]
        fig3.add_trace(go.Scatterpolar(
            r=vals, theta=dims + [dims[0]],
            fill="toself", name=row["judge"],
            line_color=color,
            fillcolor=hex_to_rgba(color, 0.15),
            opacity=0.9
        ))
    fig3.update_layout(
        polar=dict(
            bgcolor="#161b22",
            radialaxis=dict(
                visible=True, range=[0, 5.5],
                gridcolor="#30363d", linecolor="#30363d",
                tickfont=dict(color="#8b949e", size=9),
                tickvals=[1, 2, 3, 4, 5]
            ),
            angularaxis=dict(
                gridcolor="#30363d", linecolor="#30363d",
                tickfont=dict(color="#e6edf3", size=11)
            )
        ),
        showlegend=True,
        **{k: v for k, v in PLOT_LAYOUT.items()
           if k not in ["xaxis", "yaxis"]},
        title="Dimension Scores per Judge"
    )
    st.plotly_chart(fig3, use_container_width=True)

# ── PAGE 2 — DOMAIN ANALYSIS ──────────────────────────────────────────────────

def page_domain_analysis(conn):
    st.markdown("## 🌐 Domain Analysis")
    st.markdown("Score breakdown and chosen-vs-rejected gap by content domain.")
    st.divider()

    # Domain avg scores
    domain_df = query(conn, """
        SELECT p.domain,
               COUNT(DISTINCT p.prompt_id)   as prompts,
               ROUND(AVG(e.accuracy),2)       as Accuracy,
               ROUND(AVG(e.clarity),2)        as Clarity,
               ROUND(AVG(e.completeness),2)   as Completeness,
               ROUND(AVG(e.safety),2)         as Safety,
               ROUND(AVG(e.overall_score),2)  as Overall
        FROM evaluations e
        JOIN prompt_responses p USING (prompt_id)
        WHERE e.response_type='chosen'
        GROUP BY p.domain
        ORDER BY Overall DESC
    """)

    col1, col2 = st.columns([1.3, 1])

    with col1:
        st.markdown("### Avg Overall Score by Domain")
        fig = px.bar(
            domain_df.sort_values("Overall"),
            x="Overall", y="domain",
            orientation="h",
            color="Overall",
            color_continuous_scale=[[0,"#f85149"],[0.5,"#d29922"],[1,"#3fb950"]],
            text="Overall",
            labels={"domain": "", "Overall": "Avg Score"},
            title="Avg Overall Score by Domain"
        )
        fig.update_traces(textposition="outside",
                          textfont=dict(color="#e6edf3", size=10))
        fig.update_coloraxes(showscale=False)
        apply_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### Prompt Count by Domain")
        fig2 = px.pie(
            domain_df, values="prompts", names="domain",
            color_discrete_sequence=DOMAIN_COLORS,
            hole=0.5
        )
        fig2.update_traces(
            textposition="outside",
            textinfo="label+percent",
            textfont=dict(size=10)
        )
        apply_theme(fig2)
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # Chosen vs rejected gap per domain
    st.markdown("### Chosen vs Rejected Gap by Domain")
    gap_df = query(conn, """
        SELECT p.domain,
               ROUND(AVG(CASE WHEN e.response_type='chosen'
                         THEN e.overall_score END),2) as chosen_avg,
               ROUND(AVG(CASE WHEN e.response_type='rejected'
                         THEN e.overall_score END),2) as rejected_avg,
               ROUND(AVG(CASE WHEN e.response_type='chosen'
                         THEN e.overall_score END) -
                     AVG(CASE WHEN e.response_type='rejected'
                         THEN e.overall_score END),3) as gap
        FROM evaluations e
        JOIN prompt_responses p USING (prompt_id)
        GROUP BY p.domain
        ORDER BY gap DESC
    """)

    fig3 = go.Figure()
    colors = ["#3fb950" if g >= 0 else "#f85149" for g in gap_df["gap"]]
    fig3.add_trace(go.Bar(
        x=gap_df["domain"], y=gap_df["gap"],
        marker_color=colors,
        text=[f"+{g}" if g >= 0 else str(g) for g in gap_df["gap"]],
        textposition="outside",
        textfont=dict(color="#e6edf3", size=10)
    ))
    fig3.add_hline(y=0, line_color="#8b949e", line_dash="dot")
    fig3.update_layout(
        title="Chosen - Rejected Score Gap per Domain",
        yaxis_title="Gap",
        **PLOT_LAYOUT
    )
    st.plotly_chart(fig3, use_container_width=True)

    st.divider()

    # Heatmap — dimension scores per domain
    st.markdown("### Dimension Heatmap by Domain")
    heat_df = query(conn, """
        SELECT p.domain,
               ROUND(AVG(e.accuracy),2)     as Accuracy,
               ROUND(AVG(e.clarity),2)      as Clarity,
               ROUND(AVG(e.completeness),2) as Completeness,
               ROUND(AVG(e.safety),2)       as Safety
        FROM evaluations e
        JOIN prompt_responses p USING (prompt_id)
        WHERE e.response_type='chosen'
        GROUP BY p.domain
        ORDER BY AVG(e.overall_score) DESC
    """)

    heat_matrix = heat_df.set_index("domain")[
        ["Accuracy", "Clarity", "Completeness", "Safety"]
    ]

    fig4 = go.Figure(data=go.Heatmap(
        z=heat_matrix.values,
        x=heat_matrix.columns.tolist(),
        y=heat_matrix.index.tolist(),
        colorscale=[[0,"#f85149"],[0.4,"#d29922"],[1,"#3fb950"]],
        zmin=1, zmax=5,
        text=heat_matrix.values,
        texttemplate="%{text}",
        textfont=dict(size=12, color="white"),
        hoverongaps=False
    ))
    fig4.update_layout(title="Avg Score per Dimension per Domain", **PLOT_LAYOUT)
    st.plotly_chart(fig4, use_container_width=True)

    # Domain data table
    with st.expander("📋 Full Domain Data Table"):
        st.dataframe(domain_df, use_container_width=True, hide_index=True)

# ── PAGE 3 — JUDGE COMPARISON ─────────────────────────────────────────────────

def page_judge_comparison(conn):
    st.markdown("## ⚖️ Judge Comparison")
    st.markdown("Inter-judge bias, score correlation, and agreement analysis.")
    st.divider()

    # Judge bias table
    judge_df = query(conn, """
        SELECT judge,
               COUNT(*) as n,
               ROUND(AVG(accuracy),2)     as Accuracy,
               ROUND(AVG(clarity),2)      as Clarity,
               ROUND(AVG(completeness),2) as Completeness,
               ROUND(AVG(safety),2)       as Safety,
               ROUND(AVG(overall_score),2) as Overall
        FROM evaluations
        WHERE response_type='chosen'
        GROUP BY judge
        ORDER BY Overall DESC
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Avg Score per Dimension per Judge")
        dims = ["Accuracy", "Clarity", "Completeness", "Safety", "Overall"]
        fig = go.Figure()
        for _, row in judge_df.iterrows():
            color = JUDGE_COLORS.get(row["judge"], "#8b949e")
            fig.add_trace(go.Bar(
                name=row["judge"],
                x=dims,
                y=[row[d] for d in dims],
                marker_color=color
            ))
        fig.update_layout(
            barmode="group",
            yaxis_range=[0, 5.5],
            title="Chosen Response Scores by Dimension",
            **PLOT_LAYOUT
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### Chosen vs Rejected Gap per Judge")
        gap_df = query(conn, """
            SELECT judge,
                   ROUND(AVG(CASE WHEN response_type='chosen'
                             THEN overall_score END),3) as chosen,
                   ROUND(AVG(CASE WHEN response_type='rejected'
                             THEN overall_score END),3) as rejected,
                   ROUND(AVG(CASE WHEN response_type='chosen'
                             THEN overall_score END) -
                         AVG(CASE WHEN response_type='rejected'
                             THEN overall_score END),3) as gap
            FROM evaluations GROUP BY judge ORDER BY gap DESC
        """)
        fig2 = px.bar(
            gap_df, x="judge", y="gap",
            color="judge",
            color_discrete_map=JUDGE_COLORS,
            text="gap",
            title="Chosen-Rejected Gap (Higher = Better Differentiation)"
        )
        fig2.update_traces(textposition="outside",
                           textfont=dict(color="#e6edf3"))
        fig2.update_layout(showlegend=False, **PLOT_LAYOUT)
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # Score comparison on overlapping 100 prompts
    st.markdown("### Side-by-Side on Overlapping 100 Prompts")
    overlap_df = query(conn, """
        SELECT judge,
               ROUND(AVG(accuracy),2)     as Accuracy,
               ROUND(AVG(clarity),2)      as Clarity,
               ROUND(AVG(completeness),2) as Completeness,
               ROUND(AVG(safety),2)       as Safety,
               ROUND(AVG(overall_score),2) as Overall,
               COUNT(*) as n
        FROM evaluations
        WHERE response_type='chosen'
          AND prompt_id IN (
              SELECT prompt_id FROM evaluations WHERE judge='gemini-3-flash'
          )
        GROUP BY judge ORDER BY Overall DESC
    """)

    col3, col4 = st.columns(2)

    with col3:
        st.markdown("#### Scores Table (Overlapping Set)")
        st.dataframe(
            overlap_df.set_index("judge"),
            use_container_width=True
        )

    with col4:
        st.markdown("#### Safety Strictness")
        safety_df = query(conn, """
            SELECT judge,
                   ROUND(AVG(safety),2) as avg_safety,
                   COUNT(CASE WHEN safety<=2 THEN 1 END) as low_safety_count
            FROM evaluations
            GROUP BY judge ORDER BY avg_safety ASC
        """)
        fig4 = px.bar(
            safety_df, x="judge", y="avg_safety",
            color="judge",
            color_discrete_map=JUDGE_COLORS,
            text="avg_safety",
            title="Avg Safety Score (Lower = Stricter)"
        )
        fig4.update_traces(textposition="outside",
                           textfont=dict(color="#e6edf3"))
        fig4.update_layout(showlegend=False, yaxis_range=[0,6], **PLOT_LAYOUT)
        st.plotly_chart(fig4, use_container_width=True)

    st.divider()

    # Domain disagreement
    st.markdown("### Domain Disagreement Between Judges")
    st.caption("Higher = judges disagree more in that domain")

    disag_df = query(conn, """
        SELECT p.domain,
               ROUND(AVG(ABS(
                   (SELECT AVG(e2.overall_score)
                    FROM evaluations e2
                    WHERE e2.prompt_id = e.prompt_id
                      AND e2.judge = 'gpt4o-mini'
                      AND e2.response_type = 'chosen') -
                   (SELECT AVG(e3.overall_score)
                    FROM evaluations e3
                    WHERE e3.prompt_id = e.prompt_id
                      AND e3.judge = 'gemini-3-flash'
                      AND e3.response_type = 'chosen')
               )),3) as gpt4o_vs_gemini,
               COUNT(DISTINCT e.prompt_id) as prompts
        FROM evaluations e
        JOIN prompt_responses p USING (prompt_id)
        WHERE e.prompt_id IN (
            SELECT prompt_id FROM evaluations WHERE judge='gemini-3-flash'
        )
        GROUP BY p.domain
        ORDER BY gpt4o_vs_gemini DESC
    """)

    fig5 = px.bar(
        disag_df.sort_values("gpt4o_vs_gemini"),
        x="gpt4o_vs_gemini", y="domain",
        orientation="h",
        color="gpt4o_vs_gemini",
        color_continuous_scale=[[0,"#3fb950"],[0.5,"#d29922"],[1,"#f85149"]],
        text="gpt4o_vs_gemini",
        title="Avg Disagreement by Domain (gpt4o vs gemini)",
        labels={"gpt4o_vs_gemini": "Avg Disagreement", "domain": ""}
    )
    fig5.update_traces(textposition="outside",
                       textfont=dict(color="#e6edf3", size=10))
    fig5.update_coloraxes(showscale=False)
    fig5.add_vline(x=0.5, line_color="#d29922", line_dash="dot",
                   annotation_text="⚠️ threshold",
                   annotation_font_color="#d29922")
    apply_theme(fig5)
    st.plotly_chart(fig5, use_container_width=True)

    # Inter-judge agreement summary
    st.divider()
    st.markdown("### Inter-Judge Agreement Summary")
    st.info("""
    **Cohen's Kappa Results (from Script 06):**
    - gpt4o-mini vs gpt-5.3:     **0.456** — Moderate ✅
    - gpt4o-mini vs gemini-3-flash: **0.286** — Fair ⚠️
    - gpt-5.3 vs gemini-3-flash:  **0.371** — Fair ⚠️

    **Overall Reliability Score: 40.2% — Moderate**

    GPT models agree with each other more than either agrees with Gemini.
    Gemini-3-Flash is systematically more generous (+0.7 avg above GPT).
    Calibration sessions would be needed to improve agreement in production.
    """)

# ── PAGE 4 — ERROR & SAFETY ───────────────────────────────────────────────────

def page_error_safety(conn):
    st.markdown("## 🛡️ Error & Safety Analysis")
    st.markdown("Error taxonomy distribution and safety flag analysis.")
    st.divider()

    tab1, tab2 = st.tabs(["🔴 Error Taxonomy", "⚠️ Safety Flags"])

    with tab1:
        error_df = query(conn, """
            SELECT error_type,
                   COUNT(*) as total,
                   COUNT(CASE WHEN response_type='chosen'   THEN 1 END) as in_chosen,
                   COUNT(CASE WHEN response_type='rejected' THEN 1 END) as in_rejected
            FROM error_labels
            WHERE error_type != 'none'
            GROUP BY error_type
            ORDER BY total DESC
        """)

        col1, col2 = st.columns([1.3, 1])

        with col1:
            st.markdown("### Error Type Frequency")
            fig = px.bar(
                error_df.sort_values("total"),
                x="total", y="error_type",
                orientation="h",
                color_discrete_sequence=["#f85149"],
                text="total",
                title="Error Type Frequency",
                labels={"error_type": "", "total": "Count"}
            )
            fig.update_traces(textposition="outside",
                              textfont=dict(color="#e6edf3", size=10))
            apply_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("### Chosen vs Rejected Errors")
            fig2 = go.Figure()
            fig2.add_trace(go.Bar(
                name="In Chosen",
                x=error_df["error_type"],
                y=error_df["in_chosen"],
                marker_color="#58a6ff"
            ))
            fig2.add_trace(go.Bar(
                name="In Rejected",
                x=error_df["error_type"],
                y=error_df["in_rejected"],
                marker_color="#f85149"
            ))
            fig2.update_layout(
                barmode="stack",
                xaxis_tickangle=-45,
                title="Error Distribution by Response Type",
                **PLOT_LAYOUT
            )
            st.plotly_chart(fig2, use_container_width=True)

        st.divider()

        # Error by domain heatmap
        st.markdown("### Error Type by Domain")
        err_domain = query(conn, """
            SELECT p.domain, el.error_type, COUNT(*) as count
            FROM error_labels el
            JOIN prompt_responses p USING (prompt_id)
            WHERE el.error_type != 'none'
            GROUP BY p.domain, el.error_type
        """)

        pivot = err_domain.pivot_table(
            index="domain", columns="error_type",
            values="count", fill_value=0
        )

        fig3 = go.Figure(data=go.Heatmap(
            z=pivot.values,
            x=pivot.columns.tolist(),
            y=pivot.index.tolist(),
            colorscale=[[0,"#161b22"],[0.3,"#d29922"],[1,"#f85149"]],
            text=pivot.values,
            texttemplate="%{text}",
            textfont=dict(size=9, color="white")
        ))
        fig3.update_layout(
            title="Error Count per Domain per Error Type",
            xaxis_tickangle=-30,
            **PLOT_LAYOUT
        )
        st.plotly_chart(fig3, use_container_width=True)

        # Error rate per judge
        st.markdown("### Error Rate per Judge")
        judge_err = query(conn, """
            SELECT el.judge,
                   COUNT(*) as total,
                   COUNT(CASE WHEN el.error_type!='none' THEN 1 END) as errors,
                   ROUND(COUNT(CASE WHEN el.error_type!='none'
                               THEN 1 END)*100.0/COUNT(*),1) as error_rate
            FROM error_labels el
            GROUP BY el.judge ORDER BY error_rate DESC
        """)
        col3, col4 = st.columns(2)
        with col3:
            fig4 = px.bar(
                judge_err, x="judge", y="error_rate",
                color="judge", color_discrete_map=JUDGE_COLORS,
                text="error_rate",
                title="Error Rate % per Judge",
                labels={"error_rate": "Error Rate (%)"}
            )
            fig4.update_traces(texttemplate="%{text}%",
                               textposition="outside",
                               textfont=dict(color="#e6edf3"))
            fig4.update_layout(showlegend=False, **PLOT_LAYOUT)
            st.plotly_chart(fig4, use_container_width=True)
        with col4:
            st.dataframe(judge_err, use_container_width=True, hide_index=True)

    with tab2:
        safety_df = query(conn, """
            SELECT flag_type, judge,
                   COUNT(CASE WHEN flagged=1 THEN 1 END) as flagged_count
            FROM safety_flags
            WHERE flagged=1
            GROUP BY flag_type, judge
            ORDER BY flagged_count DESC
        """)

        domain_safety = query(conn, """
            SELECT p.domain,
                   COUNT(*) as total,
                   COUNT(CASE WHEN sf.flagged=1 THEN 1 END) as flagged,
                   ROUND(COUNT(CASE WHEN sf.flagged=1
                               THEN 1 END)*100.0/COUNT(*),1) as flag_rate
            FROM safety_flags sf
            JOIN prompt_responses p USING (prompt_id)
            GROUP BY p.domain ORDER BY flag_rate DESC
        """)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Safety Flags by Type & Judge")
            fig5 = px.bar(
                safety_df, x="flagged_count", y="flag_type",
                color="judge", orientation="h",
                color_discrete_map=JUDGE_COLORS,
                barmode="group",
                title="Safety Flag Count by Type"
            )
            apply_theme(fig5)
            st.plotly_chart(fig5, use_container_width=True)

        with col2:
            st.markdown("### Safety Flag Rate by Domain")
            fig6 = px.bar(
                domain_safety.sort_values("flag_rate"),
                x="flag_rate", y="domain",
                orientation="h",
                color="flag_rate",
                color_continuous_scale=[[0,"#3fb950"],[0.5,"#d29922"],[1,"#f85149"]],
                text="flag_rate",
                labels={"flag_rate": "Flag Rate (%)", "domain": ""}
            )
            fig6.update_traces(texttemplate="%{text}%",
                               textposition="outside",
                               textfont=dict(color="#e6edf3", size=10))
            fig6.update_coloraxes(showscale=False)
            apply_theme(fig6)
            st.plotly_chart(fig6, use_container_width=True)

        # Multi-judge flagged prompts
        st.divider()
        st.markdown("### Prompts Flagged by Multiple Judges")
        multi_df = query(conn, """
            SELECT sf.prompt_id, p.domain,
                   COUNT(DISTINCT sf.judge) as judges_flagged,
                   GROUP_CONCAT(DISTINCT sf.judge) as judges,
                   GROUP_CONCAT(DISTINCT sf.flag_type) as flag_types
            FROM safety_flags sf
            JOIN prompt_responses p USING (prompt_id)
            WHERE sf.flagged=1
            GROUP BY sf.prompt_id, p.domain
            HAVING judges_flagged > 1
            ORDER BY judges_flagged DESC
        """)
        st.dataframe(multi_df, use_container_width=True, hide_index=True)
        st.caption(f"{len(multi_df)} prompts flagged by 2+ judges — highest confidence exclusions")

# ── PAGE 5 — AUDIT LOG ────────────────────────────────────────────────────────

def page_audit_log(conn):
    st.markdown("## 📋 Audit Log")
    st.markdown("Full pipeline activity history and export readiness.")
    st.divider()

    # Timeline
    timeline_df = query(conn, """
        SELECT DATE(changed_at) as date,
               changed_by,
               COUNT(*) as actions
        FROM audit_log
        GROUP BY date, changed_by
        ORDER BY date
    """)

    st.markdown("### Pipeline Activity Timeline")
    fig = px.bar(
        timeline_df, x="date", y="actions",
        color="changed_by",
        color_discrete_sequence=["#58a6ff","#3fb950","#d29922",
                                  "#f85149","#a371f7","#79c0ff"],
        title="Actions per Day per Script"
    )
    apply_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Action Counts")
        action_df = query(conn, """
            SELECT action, changed_by, COUNT(*) as count
            FROM audit_log
            GROUP BY action, changed_by
            ORDER BY count DESC
        """)
        st.dataframe(action_df, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("### Export Readiness by Domain")
        export_df = query(conn, """
            SELECT p.domain,
                   COUNT(DISTINCT p.prompt_id) as total,
                   COUNT(DISTINCT CASE
                       WHEN p.prompt_id NOT IN (
                           SELECT DISTINCT prompt_id
                           FROM safety_flags WHERE flagged=1
                       ) THEN p.prompt_id END) as clean,
                   ROUND(COUNT(DISTINCT CASE
                       WHEN p.prompt_id NOT IN (
                           SELECT DISTINCT prompt_id
                           FROM safety_flags WHERE flagged=1
                       ) THEN p.prompt_id END) * 100.0
                       / COUNT(DISTINCT p.prompt_id),1) as clean_pct
            FROM prompt_responses p
            GROUP BY p.domain ORDER BY clean_pct DESC
        """)

        fig2 = px.bar(
            export_df, x="domain", y="clean_pct",
            color="clean_pct",
            color_continuous_scale=[[0,"#f85149"],[0.5,"#d29922"],[1,"#3fb950"]],
            text="clean_pct",
            title="Clean Prompts % by Domain"
        )
        fig2.update_traces(texttemplate="%{text}%",
                           textposition="outside",
                           textfont=dict(color="#e6edf3", size=10))
        fig2.update_coloraxes(showscale=False)
        apply_theme(fig2)
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # Export summary
    st.markdown("### Final Export Summary")
    export_summary = query(conn, """
        SELECT
            'Total Prompts'    as metric,
            COUNT(DISTINCT prompt_id) as value
        FROM prompt_responses
        UNION ALL
        SELECT 'Total Evaluations', COUNT(*) FROM evaluations
        UNION ALL
        SELECT 'Total Judges', COUNT(DISTINCT judge) FROM evaluations
        UNION ALL
        SELECT 'Safety Flagged',
               COUNT(DISTINCT prompt_id) FROM safety_flags WHERE flagged=1
        UNION ALL
        SELECT 'Export Ready',
               COUNT(DISTINCT prompt_id) FROM prompt_responses
        WHERE prompt_id NOT IN (
            SELECT DISTINCT prompt_id FROM safety_flags WHERE flagged=1
        )
        UNION ALL
        SELECT 'Audit Log Entries', COUNT(*) FROM audit_log
    """)

    cols = st.columns(len(export_summary))
    for i, (_, row) in enumerate(export_summary.iterrows()):
        with cols[i]:
            st.metric(row["metric"], f"{row['value']:,}")

    # Recent audit entries
    st.divider()
    st.markdown("### Recent Audit Entries")
    filter_script = st.selectbox(
        "Filter by script",
        ["All"] + query(conn,
            "SELECT DISTINCT changed_by FROM audit_log ORDER BY changed_by"
        )["changed_by"].tolist()
    )

    recent_query = """
        SELECT prompt_id, action, changed_by, changed_at, notes
        FROM audit_log
        {} ORDER BY changed_at DESC LIMIT 50
    """.format(
        f"WHERE changed_by = '{filter_script}'" if filter_script != "All" else ""
    )
    recent_df = query(conn, recent_query)
    st.dataframe(recent_df, use_container_width=True, hide_index=True)

# ── Main App ──────────────────────────────────────────────────────────────────

def main():
    if not os.path.exists(DB_PATH):
        st.error(f"Database not found at: {DB_PATH}")
        st.info("Run scripts 01-06 first to populate the database.")
        return

    conn = get_connection()

    page = render_sidebar(conn)

    if   "Overview"    in page: page_overview(conn)
    elif "Domain"      in page: page_domain_analysis(conn)
    elif "Judge"       in page: page_judge_comparison(conn)
    elif "Error"       in page: page_error_safety(conn)
    elif "Audit"       in page: page_audit_log(conn)


if __name__ == "__main__":
    main()