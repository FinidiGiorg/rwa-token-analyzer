"""
RWA Intelligence Dashboard
Streamlit frontend for the XRPL RWA Analysis Pipeline
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
from dotenv import load_dotenv

load_dotenv()

# ─── Page Config ────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="RWA Intelligence | XRPL",
    page_icon="🔗",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background-color: #0a0e1a;
        color: #e2e8f0;
    }

    /* Header */
    .hero-title {
        font-family: 'Space Mono', monospace;
        font-size: 2.4rem;
        font-weight: 700;
        color: #00d4ff;
        letter-spacing: -0.02em;
        line-height: 1.1;
        margin-bottom: 0.2rem;
    }
    .hero-subtitle {
        font-family: 'DM Sans', sans-serif;
        font-size: 1rem;
        color: #64748b;
        font-weight: 300;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }

    /* Quality Score */
    .quality-badge {
        display: inline-block;
        font-family: 'Space Mono', monospace;
        font-size: 3rem;
        font-weight: 700;
        padding: 0.5rem 1.5rem;
        border-radius: 8px;
        margin-bottom: 0.3rem;
    }
    .quality-high   { color: #22c55e; border: 2px solid #22c55e33; background: #22c55e11; }
    .quality-medium { color: #f59e0b; border: 2px solid #f59e0b33; background: #f59e0b11; }
    .quality-low    { color: #ef4444; border: 2px solid #ef444433; background: #ef444411; }

    /* KPI Cards */
    .kpi-card {
        background: #111827;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
        transition: border-color 0.2s;
    }
    .kpi-card:hover { border-color: #00d4ff44; }
    .kpi-label {
        font-size: 0.72rem;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-weight: 500;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        font-family: 'Space Mono', monospace;
        font-size: 1.35rem;
        font-weight: 700;
        color: #f1f5f9;
        line-height: 1.2;
    }
    .kpi-unit {
        font-size: 0.75rem;
        color: #00d4ff;
        font-weight: 500;
        margin-top: 0.1rem;
    }

    /* News Cards */
    .news-card {
        background: #111827;
        border: 1px solid #1e293b;
        border-left: 3px solid #00d4ff;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .news-card a {
        color: #e2e8f0;
        text-decoration: none;
        font-size: 0.95rem;
        font-weight: 500;
        line-height: 1.4;
    }
    .news-card a:hover { color: #00d4ff; }
    .news-tag {
        display: inline-block;
        font-size: 0.65rem;
        color: #00d4ff;
        background: #00d4ff11;
        border: 1px solid #00d4ff33;
        border-radius: 4px;
        padding: 0.1rem 0.5rem;
        margin-bottom: 0.4rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    /* Section headers */
    .section-header {
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.15em;
        border-bottom: 1px solid #1e293b;
        padding-bottom: 0.5rem;
        margin-bottom: 1.2rem;
        margin-top: 2rem;
    }

    /* Divider */
    hr { border-color: #1e293b !important; }

    /* Streamlit overrides */
    .stButton > button {
        background: #00d4ff;
        color: #0a0e1a;
        font-family: 'Space Mono', monospace;
        font-size: 0.8rem;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.5rem;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; }

    .stTextInput > div > div > input {
        background: #111827;
        color: #e2e8f0;
        border: 1px solid #1e293b;
        border-radius: 8px;
        font-family: 'DM Sans', sans-serif;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #1e293b;
        border-radius: 8px;
    }

    /* Status badges */
    .status-ok  { color: #22c55e; font-family: 'Space Mono', monospace; font-size: 0.85rem; }
    .status-err { color: #ef4444; font-family: 'Space Mono', monospace; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)


# ─── Header ─────────────────────────────────────────────────────────────────

col_title, col_status = st.columns([3, 1])
with col_title:
    st.markdown('<div class="hero-title">RWA Intelligence</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-subtitle">XRPL On-Chain Analysis · Real World Assets</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── Query Input ─────────────────────────────────────────────────────────────

default_q = os.getenv("RWA_DEFAULT_QUESTION", "Analyze RLUSD token on XRPL")

col_input, col_btn = st.columns([4, 1])
with col_input:
    question = st.text_input(
        label="Query",
        value=default_q,
        label_visibility="collapsed",
        placeholder="e.g. Analyze RLUSD token on XRPL...",
    )
with col_btn:
    run = st.button("▶  Run Pipeline")


# ─── Pipeline Runner (cached) ────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def cached_pipeline(q: str):
    from main import run_pipeline
    return run_pipeline(q)


# ─── Main Logic ─────────────────────────────────────────────────────────────

if run or "results" in st.session_state:

    if run:
        with st.spinner("Running pipeline agents..."):
            results = cached_pipeline(question)
        st.session_state["results"] = results
    else:
        results = st.session_state["results"]

    # ── Error guard ────────────────────────────────────────────────────────
    if "error" in results:
        st.error(f"Pipeline error: {results['error']}")
        st.stop()

    quality_score  = results.get("quality_score", 0)
    analysis       = results.get("analysis_output", {})
    news           = results.get("news_output", {})
    clean_df       = results.get("clean_dataframe", pd.DataFrame())
    raw_df         = results.get("raw_dataframe", pd.DataFrame())
    kpis           = analysis.get("kpis", [])
    news_list      = news.get("news_list", [])

    st.markdown("---")

    # ── Row 1: Quality Score + KPI Cards ───────────────────────────────────
    st.markdown('<div class="section-header">Pipeline Output</div>', unsafe_allow_html=True)

    q_class = "quality-high" if quality_score >= 80 else ("quality-medium" if quality_score >= 60 else "quality-low")
    q_label = "Excellent" if quality_score >= 80 else ("Acceptable" if quality_score >= 60 else "Low")

    col_q, col_kpis = st.columns([1, 3])

    with col_q:
        st.markdown(f"""
        <div style="text-align:center; padding: 1.5rem; background:#111827;
                    border:1px solid #1e293b; border-radius:12px; height:100%;">
            <div style="font-size:0.7rem; color:#475569; text-transform:uppercase;
                        letter-spacing:0.12em; margin-bottom:0.8rem;">Data Quality</div>
            <div class="quality-badge {q_class}">{quality_score}</div>
            <div style="font-size:0.75rem; color:#64748b; margin-top:0.4rem;">{q_label}</div>
        </div>
        """, unsafe_allow_html=True)

    with col_kpis:
        if kpis:
            cols = st.columns(min(len(kpis), 3))
            for i, kpi in enumerate(kpis):
                col = cols[i % len(cols)]
                with col:
                    name  = kpi.get("name", "")
                    value = kpi.get("value", "")
                    unit  = kpi.get("unit", "")
                    # Format large numbers
                    try:
                        v = float(value)
                        if v >= 1_000_000_000:
                            display_val = f"{v/1_000_000_000:.2f}B"
                        elif v >= 1_000_000:
                            display_val = f"{v/1_000_000:.2f}M"
                        elif v >= 1_000:
                            display_val = f"{v/1_000:.2f}K"
                        else:
                            display_val = f"{v:,.4f}" if v < 1 else f"{v:,.2f}"
                    except (ValueError, TypeError):
                        display_val = str(value)

                    st.markdown(f"""
                    <div class="kpi-card">
                        <div class="kpi-label">{name}</div>
                        <div class="kpi-value">{display_val}</div>
                        <div class="kpi-unit">{unit}</div>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("No KPIs returned by the analysis agent.")

    # ── Row 2: Charts ──────────────────────────────────────────────────────
    if not clean_df.empty:
        st.markdown('<div class="section-header">On-Chain Data</div>', unsafe_allow_html=True)
        col_chart1, col_chart2 = st.columns(2)

        with col_chart1:
            # Volume over time (if date-like column exists)
            date_cols   = [c for c in clean_df.columns if any(k in c.lower() for k in ["date", "time", "close", "ledger"])]
            volume_cols = [c for c in clean_df.columns if any(k in c.lower() for k in ["volume", "amount", "value"])]

            if date_cols and volume_cols:
                try:
                    plot_df = clean_df[[date_cols[0], volume_cols[0]]].copy()
                    plot_df.columns = ["date", "volume"]
                    plot_df["date"] = pd.to_datetime(plot_df["date"], errors="coerce")
                    plot_df = plot_df.dropna().sort_values("date")

                    fig = px.area(
                        plot_df, x="date", y="volume",
                        title="Volume Over Time",
                        color_discrete_sequence=["#00d4ff"],
                    )
                    fig.update_layout(
                        plot_bgcolor="#111827", paper_bgcolor="#111827",
                        font_color="#94a3b8", title_font_color="#e2e8f0",
                        xaxis=dict(showgrid=False, color="#334155"),
                        yaxis=dict(showgrid=True, gridcolor="#1e293b", color="#334155"),
                        margin=dict(l=10, r=10, t=40, b=10),
                    )
                    fig.update_traces(fillcolor="#00d4ff22", line_color="#00d4ff")
                    st.plotly_chart(fig, use_container_width=True)
                except Exception:
                    st.caption("Could not render volume chart.")
            else:
                st.caption("No time-series columns detected for volume chart.")

        with col_chart2:
            # Wallet concentration (if account/wallet column exists)
            wallet_cols = [c for c in clean_df.columns if any(k in c.lower() for k in ["account", "wallet", "address", "issuer", "destination"])]
            amount_cols = [c for c in clean_df.columns if any(k in c.lower() for k in ["volume", "amount", "value"])]

            if wallet_cols and amount_cols:
                try:
                    wallet_df = (
                        clean_df.groupby(wallet_cols[0])[amount_cols[0]]
                        .sum()
                        .sort_values(ascending=False)
                        .head(10)
                        .reset_index()
                    )
                    wallet_df.columns = ["wallet", "volume"]
                    wallet_df["wallet_short"] = wallet_df["wallet"].str[:8] + "..."

                    fig2 = px.bar(
                        wallet_df, x="wallet_short", y="volume",
                        title="Top 10 Wallets by Volume",
                        color_discrete_sequence=["#00d4ff"],
                    )
                    fig2.update_layout(
                        plot_bgcolor="#111827", paper_bgcolor="#111827",
                        font_color="#94a3b8", title_font_color="#e2e8f0",
                        xaxis=dict(showgrid=False, color="#334155", title=""),
                        yaxis=dict(showgrid=True, gridcolor="#1e293b", color="#334155"),
                        margin=dict(l=10, r=10, t=40, b=10),
                    )
                    st.plotly_chart(fig2, use_container_width=True)
                except Exception:
                    st.caption("Could not render wallet chart.")
            else:
                st.caption("No wallet/amount columns detected.")

    # ── Row 3: News ────────────────────────────────────────────────────────
    if news_list:
        st.markdown('<div class="section-header">Market Intelligence</div>', unsafe_allow_html=True)
        news_cols = st.columns(2)
        for i, item in enumerate(news_list):
            title = item.get("title", "No title")
            url   = item.get("url", "#")
            with news_cols[i % 2]:
                st.markdown(f"""
                <div class="news-card">
                    <div class="news-tag">RWA · XRPL</div><br>
                    <a href="{url}" target="_blank">{title}</a>
                </div>
                """, unsafe_allow_html=True)

    # ── Row 4: Raw DataFrames ──────────────────────────────────────────────
    st.markdown('<div class="section-header">Raw Data</div>', unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["🧹  Clean DataFrame", "📦  Raw DataFrame"])

    with tab1:
        if not clean_df.empty:
            st.markdown(f"<span style='color:#475569; font-size:0.8rem;'>{len(clean_df):,} rows · {len(clean_df.columns)} columns</span>", unsafe_allow_html=True)
            st.dataframe(clean_df, use_container_width=True, height=350)
        else:
            st.caption("No clean dataframe available.")

    with tab2:
        if not raw_df.empty:
            st.markdown(f"<span style='color:#475569; font-size:0.8rem;'>{len(raw_df):,} rows · {len(raw_df.columns)} columns</span>", unsafe_allow_html=True)
            st.dataframe(raw_df, use_container_width=True, height=350)
        else:
            st.caption("No raw dataframe available.")

else:
    # ── Empty state ────────────────────────────────────────────────────────
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align:center; color:#334155; padding: 4rem 0;">
        <div style="font-size:3rem; margin-bottom:1rem;">🔗</div>
        <div style="font-family:'Space Mono',monospace; font-size:1rem; margin-bottom:0.5rem; color:#475569;">
            Enter a query and run the pipeline
        </div>
        <div style="font-size:0.8rem; color:#334155;">
            XRPL · RWA · On-Chain Analytics
        </div>
    </div>
    """, unsafe_allow_html=True)