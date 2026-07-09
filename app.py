"""
app.py — Telco Customer Churn Prediction · Streamlit Application
=================================================================
A production-quality, dark-themed dashboard featuring:
  • Animated gradient hero section
  • Live EDA charts cached from disk
  • Glassmorphism result cards
  • Gauge-style risk meter (pure CSS + HTML)
  • CSV download of prediction results
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # headless backend — no display needed
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from predict import ChurnPredictor

# ─────────────────────────────────────────────────────────────────────────────
# Page configuration (must be the FIRST Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnSense · Synent Technologies",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "dataset.csv"

# ─────────────────────────────────────────────────────────────────────────────
# Global CSS — dark glassmorphism theme
# ─────────────────────────────────────────────────────────────────────────────
GLOBAL_CSS = """
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Root palette ── */
:root {
    --bg-deep:      #0d0f18;
    --bg-card:      rgba(255,255,255,0.06);
    --accent-blue:  #4f8fff;
    --accent-cyan:  #00d4ff;
    --accent-red:   #ff4f6e;
    --accent-green: #00e5a0;
    --accent-amber: #ffbb33;
    --text-primary: #e8eaf6;
    --text-muted:   #8b93b5;
    --border:       rgba(255,255,255,0.10);
    --shadow:       0 8px 32px rgba(0,0,0,0.40);
}

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: var(--text-primary);
}

/* Dark page background */
.stApp {
    background: linear-gradient(135deg, #0d0f18 0%, #111827 60%, #0f172a 100%);
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d0f18 0%, #131625 100%);
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * {
    color: var(--text-primary) !important;
}

/* ── Remove default Streamlit header padding ── */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

/* ── Hero banner ── */
.hero-banner {
    background: linear-gradient(135deg, #1a1f3a 0%, #0d1f4e 40%, #0a2744 100%);
    border: 1px solid rgba(79,143,255,0.25);
    border-radius: 20px;
    padding: 3rem 3.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
    box-shadow: var(--shadow);
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 320px; height: 320px;
    background: radial-gradient(circle, rgba(79,143,255,0.18) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-banner h1 {
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(90deg, #4f8fff, #00d4ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.5rem;
}
.hero-banner p {
    color: var(--text-muted);
    font-size: 1.05rem;
    max-width: 640px;
    line-height: 1.65;
    margin: 0;
}

/* ── Glass card ── */
.glass-card {
    background: var(--bg-card);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.6rem 1.8rem;
    box-shadow: var(--shadow);
    margin-bottom: 1.4rem;
}

/* ── KPI metric tile ── */
.kpi-tile {
    background: rgba(79,143,255,0.08);
    border: 1px solid rgba(79,143,255,0.22);
    border-radius: 14px;
    padding: 1.4rem;
    text-align: center;
    transition: transform .2s ease, box-shadow .2s ease;
}
.kpi-tile:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 40px rgba(79,143,255,0.20);
}
.kpi-tile .kpi-value {
    font-size: 2.2rem;
    font-weight: 700;
    color: var(--accent-cyan);
    letter-spacing: -0.5px;
}
.kpi-tile .kpi-label {
    font-size: 0.82rem;
    color: var(--text-muted);
    margin-top: 4px;
    text-transform: uppercase;
    letter-spacing: 1.2px;
}

/* ── Section label ── */
.section-label {
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--accent-blue);
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 8px;
}
.section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
}

/* ── Result card — Churn ── */
.result-churn {
    background: linear-gradient(135deg, rgba(255,79,110,0.15) 0%, rgba(255,79,110,0.05) 100%);
    border: 1px solid rgba(255,79,110,0.45);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    animation: fadeSlideIn 0.5s ease forwards;
}
.result-churn .result-icon { font-size: 3.5rem; }
.result-churn .result-title {
    font-size: 1.7rem;
    font-weight: 700;
    color: var(--accent-red);
    margin: 0.4rem 0;
}

/* ── Result card — Retain ── */
.result-retain {
    background: linear-gradient(135deg, rgba(0,229,160,0.15) 0%, rgba(0,229,160,0.05) 100%);
    border: 1px solid rgba(0,229,160,0.45);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    animation: fadeSlideIn 0.5s ease forwards;
}
.result-retain .result-icon { font-size: 3.5rem; }
.result-retain .result-title {
    font-size: 1.7rem;
    font-weight: 700;
    color: var(--accent-green);
    margin: 0.4rem 0;
}

/* ── Risk badge ── */
.risk-badge-high   { background: rgba(255,79,110,0.20); color: #ff4f6e; border: 1px solid #ff4f6e; }
.risk-badge-medium { background: rgba(255,187,51,0.20); color: #ffbb33; border: 1px solid #ffbb33; }
.risk-badge-low    { background: rgba(0,229,160,0.20);  color: #00e5a0; border: 1px solid #00e5a0; }
.risk-badge {
    display: inline-block;
    border-radius: 20px;
    padding: 4px 16px;
    font-size: 0.82rem;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
}

/* ── Probability bar ── */
.prob-bar-track {
    background: rgba(255,255,255,0.08);
    border-radius: 8px;
    height: 12px;
    overflow: hidden;
    margin-top: 6px;
}
.prob-bar-fill-churn {
    height: 100%;
    border-radius: 8px;
    background: linear-gradient(90deg, #ff4f6e, #ff8f6e);
    transition: width 0.8s ease;
}
.prob-bar-fill-retain {
    height: 100%;
    border-radius: 8px;
    background: linear-gradient(90deg, #00e5a0, #00d4ff);
    transition: width 0.8s ease;
}

/* ── Streamlit button override ── */
.stButton > button {
    background: linear-gradient(135deg, #4f8fff, #00d4ff) !important;
    color: #0d0f18 !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.75rem 2.4rem !important;
    font-size: 1rem !important;
    transition: opacity .2s ease, transform .2s ease !important;
    width: 100%;
}
.stButton > button:hover {
    opacity: 0.88 !important;
    transform: translateY(-2px) !important;
}

/* ── Streamlit form inputs ── */
.stSelectbox > div > div,
.stNumberInput > div > div > input,
.stSlider > div {
    background: rgba(255,255,255,0.06) !important;
    border-color: var(--border) !important;
    color: var(--text-primary) !important;
    border-radius: 8px !important;
}

/* ── Streamlit metric override ── */
[data-testid="stMetricValue"] {
    font-size: 1.8rem !important;
    color: var(--accent-cyan) !important;
}
[data-testid="stMetricLabel"] {
    color: var(--text-muted) !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.04);
    border-radius: 12px;
    padding: 4px;
    gap: 2px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: var(--text-muted) !important;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(79,143,255,0.30), rgba(0,212,255,0.20)) !important;
    color: var(--accent-cyan) !important;
}

/* ── Fade-in animation ── */
@keyframes fadeSlideIn {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0); }
}
.fade-in { animation: fadeSlideIn 0.6s ease forwards; }

/* ── Divider ── */
.styled-divider {
    border: none;
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--border), transparent);
    margin: 1.8rem 0;
}

/* ── Info/tip pill ── */
.info-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(79,143,255,0.12);
    border: 1px solid rgba(79,143,255,0.30);
    border-radius: 20px;
    padding: 6px 14px;
    font-size: 0.85rem;
    color: #a8bfff;
    margin-bottom: 1.2rem;
}

/* ── Sidebar nav ── */
.nav-item {
    padding: 10px 14px;
    border-radius: 10px;
    margin-bottom: 4px;
    cursor: pointer;
    transition: background .2s ease;
    font-weight: 500;
}
.nav-item:hover {
    background: rgba(79,143,255,0.15);
}
</style>
"""

# ─────────────────────────────────────────────────────────────────────────────
# Cached data & model loaders
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_predictor() -> ChurnPredictor | None:
    """Load model artifacts once and cache for the session lifetime."""
    try:
        return ChurnPredictor()
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame | None:
    """Read and lightly clean the raw dataset; cached across reruns."""
    if not DATA_PATH.exists():
        return None
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.dropna(subset=["TotalCharges"], inplace=True)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Plot helpers (always return Figure objects — no plt.show())
# ─────────────────────────────────────────────────────────────────────────────

def _dark_fig(figsize=(8, 4)) -> tuple[plt.Figure, plt.Axes]:
    """Return a Figure/Axes pair styled to match the dark theme."""
    fig, ax = plt.subplots(figsize=figsize, facecolor="#111827")
    ax.set_facecolor("#111827")
    ax.tick_params(colors="#8b93b5", labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1e2740")
    return fig, ax


@st.cache_data(show_spinner=False)
def plot_churn_distribution(df: pd.DataFrame) -> plt.Figure:
    counts = df["Churn"].value_counts()
    labels = ["Retain", "Churn"]
    sizes  = [counts.get("No", 0), counts.get("Yes", 0)]
    colors = ["#00e5a0", "#ff4f6e"]

    fig, ax = plt.subplots(figsize=(4, 4), facecolor="#111827")
    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        colors=colors,
        wedgeprops=dict(width=0.6, edgecolor="#111827", linewidth=2),
        textprops=dict(color="#e8eaf6", fontsize=11),
    )
    for a in autotexts:
        a.set_color("#e8eaf6")
        a.set_fontsize(11)
        a.set_fontweight("bold")
    ax.set_title("Churn vs. Retain Split", color="#e8eaf6", fontsize=12, pad=14)
    fig.tight_layout()
    return fig


@st.cache_data(show_spinner=False)
def plot_tenure_churn(df: pd.DataFrame) -> plt.Figure:
    fig, ax = _dark_fig((7, 3.5))
    for label, color, ls in [("No", "#00e5a0", "-"), ("Yes", "#ff4f6e", "--")]:
        subset = df[df["Churn"] == label]["tenure"]
        ax.hist(subset, bins=30, alpha=0.72, color=color, edgecolor="none", label=label)
    ax.set_xlabel("Tenure (months)", color="#8b93b5", fontsize=9)
    ax.set_ylabel("Customer Count", color="#8b93b5", fontsize=9)
    ax.set_title("Tenure Distribution by Churn", color="#e8eaf6", fontsize=11)
    ax.legend(title="Churn", title_fontsize=8, fontsize=8,
              labelcolor="#e8eaf6", facecolor="#1e2740", edgecolor="#1e2740")
    ax.yaxis.label.set_color("#8b93b5")
    fig.tight_layout()
    return fig


@st.cache_data(show_spinner=False)
def plot_contract_churn(df: pd.DataFrame) -> plt.Figure:
    fig, ax = _dark_fig((7, 3.5))
    contracts = df.groupby(["Contract", "Churn"]).size().unstack(fill_value=0)
    contracts_pct = contracts.div(contracts.sum(axis=1), axis=0) * 100

    x = np.arange(len(contracts_pct))
    width = 0.38
    ax.bar(x - width/2, contracts_pct.get("No", 0), width, color="#00e5a0", alpha=0.85, label="Retain")
    ax.bar(x + width/2, contracts_pct.get("Yes", 0), width, color="#ff4f6e", alpha=0.85, label="Churn")
    ax.set_xticks(x)
    ax.set_xticklabels(contracts_pct.index, color="#8b93b5", fontsize=9)
    ax.set_ylabel("Percentage (%)", color="#8b93b5", fontsize=9)
    ax.set_title("Churn Rate by Contract Type", color="#e8eaf6", fontsize=11)
    ax.legend(fontsize=8, labelcolor="#e8eaf6", facecolor="#1e2740", edgecolor="#1e2740")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    return fig


@st.cache_data(show_spinner=False)
def plot_monthly_charges(df: pd.DataFrame) -> plt.Figure:
    fig, ax = _dark_fig((7, 3.5))
    for label, color in [("No", "#00e5a0"), ("Yes", "#ff4f6e")]:
        subset = df[df["Churn"] == label]["MonthlyCharges"]
        ax.hist(subset, bins=30, alpha=0.70, color=color, edgecolor="none",
                label=f"{'Retain' if label == 'No' else 'Churn'}")
    ax.set_xlabel("Monthly Charges ($)", color="#8b93b5", fontsize=9)
    ax.set_ylabel("Count", color="#8b93b5", fontsize=9)
    ax.set_title("Monthly Charges by Churn Status", color="#e8eaf6", fontsize=11)
    ax.legend(fontsize=8, labelcolor="#e8eaf6", facecolor="#1e2740", edgecolor="#1e2740")
    fig.tight_layout()
    return fig


def build_probability_gauge_html(probability: float, risk_level: str) -> str:
    """Return an SVG arc gauge showing churn probability."""
    pct = probability * 100
    # Map 0–100% to 0–180° arc
    angle = pct * 1.8  # degrees of arc filled (max 180)
    # Gauge color
    color = {"High": "#ff4f6e", "Medium": "#ffbb33", "Low": "#00e5a0"}[risk_level]

    return f"""
    <div style="display:flex; flex-direction:column; align-items:center; padding:12px 0;">
        <svg viewBox="0 0 200 110" width="200" height="110">
            <!-- Track arc -->
            <path d="M 20 100 A 80 80 0 0 1 180 100"
                  stroke="rgba(255,255,255,0.10)"
                  stroke-width="16" fill="none" stroke-linecap="round"/>
            <!-- Filled arc (approximated as a dash-offset trick on a full circle) -->
            <path d="M 20 100 A 80 80 0 0 1 180 100"
                  stroke="{color}"
                  stroke-width="16" fill="none" stroke-linecap="round"
                  stroke-dasharray="{angle * 2.513 / 180 * 251.3:.0f} 999"
                  opacity="0.9"/>
            <!-- Centre label -->
            <text x="100" y="95" text-anchor="middle"
                  font-size="26" font-weight="700"
                  fill="{color}" font-family="Inter,sans-serif">
                {pct:.0f}%
            </text>
            <text x="100" y="110" text-anchor="middle"
                  font-size="10" fill="#8b93b5" font-family="Inter,sans-serif">
                CHURN PROBABILITY
            </text>
        </svg>
        <span class="risk-badge risk-badge-{risk_level.lower()}">{risk_level} Risk</span>
    </div>
    """


def result_to_csv(result: dict, input_data: dict) -> bytes:
    """Serialise prediction result + input to a CSV for download."""
    row = {**input_data, **result}
    buf = io.StringIO()
    pd.DataFrame([row]).to_csv(buf, index=False)
    return buf.getvalue().encode()


# ─────────────────────────────────────────────────────────────────────────────
# App entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

    predictor = load_predictor()
    df = load_dataset()

    # ── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align:center; padding: 1.2rem 0 1rem;">
                <div style="font-size:2.4rem;">⚡</div>
                <div style="font-weight:700; font-size:1.1rem; color:#4f8fff;">ChurnSense</div>
                <div style="font-size:0.75rem; color:#8b93b5; margin-top:2px;">Synent Technologies</div>
            </div>
            <hr style="border:none;height:1px;background:rgba(255,255,255,0.08);margin:0.5rem 0 1rem;">
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigate",
            ["🏠  Home", "🔮  Predict", "📊  Insights", "ℹ️  About"],
            label_visibility="collapsed",
        )

        st.markdown("<br>", unsafe_allow_html=True)

        if df is not None:
            churn_rate = (df["Churn"] == "Yes").mean() * 100
            st.markdown(
                f"""
                <div class="glass-card" style="padding:1rem 1.2rem; margin-bottom:0;">
                    <div style="font-size:0.72rem;color:#8b93b5;letter-spacing:1px;text-transform:uppercase;">Dataset Summary</div>
                    <div style="margin-top:0.7rem;">
                        <div style="display:flex;justify-content:space-between;font-size:0.85rem;">
                            <span style="color:#8b93b5;">Customers</span>
                            <span style="color:#e8eaf6;font-weight:600;">{len(df):,}</span>
                        </div>
                        <div style="display:flex;justify-content:space-between;font-size:0.85rem;margin-top:4px;">
                            <span style="color:#8b93b5;">Features</span>
                            <span style="color:#e8eaf6;font-weight:600;">{len(df.columns) - 1}</span>
                        </div>
                        <div style="display:flex;justify-content:space-between;font-size:0.85rem;margin-top:4px;">
                            <span style="color:#8b93b5;">Churn Rate</span>
                            <span style="color:#ff4f6e;font-weight:600;">{churn_rate:.1f}%</span>
                        </div>
                        <div style="display:flex;justify-content:space-between;font-size:0.85rem;margin-top:4px;">
                            <span style="color:#8b93b5;">Model ROC-AUC</span>
                            <span style="color:#00e5a0;font-weight:600;">0.8346</span>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ─────────────────────────────────────────────────────────────────────────
    # PAGE: HOME
    # ─────────────────────────────────────────────────────────────────────────
    if page == "🏠  Home":
        st.markdown(
            """
            <div class="hero-banner fade-in">
                <div style="font-size:0.75rem;letter-spacing:2px;text-transform:uppercase;color:#4f8fff;margin-bottom:0.7rem;">
                    ⚡ Synent Technologies · Data Science Internship · Task 9
                </div>
                <h1>ChurnSense</h1>
                <p>
                    An end-to-end machine learning solution that predicts customer churn in the
                    telecommunications industry — helping retention teams act before customers leave.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # KPI row
        if df is not None:
            churn_rate = (df["Churn"] == "Yes").mean() * 100
            retain_ct  = (df["Churn"] == "No").sum()
            churn_ct   = (df["Churn"] == "Yes").sum()
            avg_mc     = df["MonthlyCharges"].mean()

            kpi_html = f"""
            <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin-bottom:2rem;">
                <div class="kpi-tile">
                    <div class="kpi-value">{len(df):,}</div>
                    <div class="kpi-label">Total Customers</div>
                </div>
                <div class="kpi-tile">
                    <div class="kpi-value" style="color:#ff4f6e;">{churn_rate:.1f}%</div>
                    <div class="kpi-label">Churn Rate</div>
                </div>
                <div class="kpi-tile">
                    <div class="kpi-value" style="color:#00e5a0;">{retain_ct:,}</div>
                    <div class="kpi-label">Retained</div>
                </div>
                <div class="kpi-tile">
                    <div class="kpi-value" style="color:#ffbb33;">${avg_mc:.0f}</div>
                    <div class="kpi-label">Avg Monthly Charge</div>
                </div>
            </div>
            """
            st.markdown(kpi_html, unsafe_allow_html=True)

        # Project overview cards
        st.markdown('<div class="section-label">PROJECT OVERVIEW</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown(
                """
                <div class="glass-card">
                    <div style="font-size:1.8rem;margin-bottom:0.6rem;">🎯</div>
                    <div style="font-weight:600;color:#e8eaf6;margin-bottom:0.4rem;">Business Problem</div>
                    <div style="font-size:0.88rem;color:#8b93b5;line-height:1.6;">
                        Acquiring a new telecom customer costs 5× more than retaining one.
                        Early identification of at-risk customers enables proactive, targeted offers.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with c2:
            st.markdown(
                """
                <div class="glass-card">
                    <div style="font-size:1.8rem;margin-bottom:0.6rem;">🧪</div>
                    <div style="font-weight:600;color:#e8eaf6;margin-bottom:0.4rem;">ML Pipeline</div>
                    <div style="font-size:0.88rem;color:#8b93b5;line-height:1.6;">
                        ColumnTransformer (StandardScaler + OneHotEncoder) → Random Forest (200 trees).
                        Achieves <strong style="color:#00e5a0;">0.83 ROC-AUC</strong> on held-out test data.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with c3:
            st.markdown(
                """
                <div class="glass-card">
                    <div style="font-size:1.8rem;margin-bottom:0.6rem;">🚀</div>
                    <div style="font-weight:600;color:#e8eaf6;margin-bottom:0.4rem;">Deployment</div>
                    <div style="font-size:0.88rem;color:#8b93b5;line-height:1.6;">
                        Serialised model served via Streamlit. Predictions in &lt;100ms.
                        Download results as CSV. Cloud-deployable via Streamlit Community Cloud.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Quick churn chart
        if df is not None:
            st.markdown('<div class="section-label" style="margin-top:1rem;">CHURN SPLIT</div>', unsafe_allow_html=True)
            fc, _ = st.columns([1, 2])
            with fc:
                st.pyplot(plot_churn_distribution(df), use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────────
    # PAGE: PREDICT
    # ─────────────────────────────────────────────────────────────────────────
    elif page == "🔮  Predict":
        st.markdown(
            """
            <div class="hero-banner fade-in" style="padding:2rem 2.5rem;">
                <h1 style="font-size:2rem;">Customer Churn Predictor</h1>
                <p>Fill in the customer profile below and click <strong>Analyse</strong> to receive an instant churn risk assessment.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if predictor is None:
            st.error(
                "⚠️ Model artifacts not found. Run `python train_model.py` from the project root first.",
                icon="🚫",
            )
            st.stop()

        with st.form("churn_form", clear_on_submit=False):
            st.markdown('<div class="section-label">DEMOGRAPHICS</div>', unsafe_allow_html=True)
            d1, d2, d3, d4 = st.columns(4)
            gender   = d1.selectbox("Gender",          ["Female", "Male"])
            senior   = d2.selectbox("Senior Citizen",  ["No", "Yes"])
            partner  = d3.selectbox("Partner",         ["Yes", "No"])
            deps     = d4.selectbox("Dependents",      ["No", "Yes"])

            st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)
            st.markdown('<div class="section-label">SERVICES & ACCOUNT</div>', unsafe_allow_html=True)

            s1, s2, s3 = st.columns(3)
            with s1:
                tenure   = st.slider("Tenure (months)", 0, 72, 12)
                phone    = st.selectbox("Phone Service",   ["Yes", "No"])
                multiple = st.selectbox("Multiple Lines",  ["No", "Yes", "No phone service"])
                internet = st.selectbox("Internet Service",["DSL", "Fiber optic", "No"])

            with s2:
                security  = st.selectbox("Online Security",  ["No", "Yes", "No internet service"])
                backup    = st.selectbox("Online Backup",    ["No", "Yes", "No internet service"])
                protection= st.selectbox("Device Protection",["No", "Yes", "No internet service"])
                support   = st.selectbox("Tech Support",     ["No", "Yes", "No internet service"])

            with s3:
                streaming_tv     = st.selectbox("Streaming TV",     ["No", "Yes", "No internet service"])
                streaming_movies = st.selectbox("Streaming Movies",  ["No", "Yes", "No internet service"])
                contract  = st.selectbox("Contract Type",   ["Month-to-month", "One year", "Two year"])
                paperless = st.selectbox("Paperless Billing",["Yes", "No"])
                payment   = st.selectbox("Payment Method",  [
                    "Electronic check", "Mailed check",
                    "Bank transfer (automatic)", "Credit card (automatic)"
                ])

            st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)
            st.markdown('<div class="section-label">CHARGES</div>', unsafe_allow_html=True)
            ch1, ch2 = st.columns(2)
            monthly_charges = ch1.number_input("Monthly Charges ($)", 0.0, 200.0, 65.0, step=0.5)
            total_charges   = ch2.number_input("Total Charges ($)",   0.0, 10000.0, monthly_charges * max(tenure, 1), step=1.0)

            submitted = st.form_submit_button("⚡  Analyse Customer", use_container_width=True)

        if submitted:
            input_data = {
                "gender": gender,
                "SeniorCitizen": 1 if senior == "Yes" else 0,
                "Partner": partner,
                "Dependents": deps,
                "tenure": tenure,
                "PhoneService": phone,
                "MultipleLines": multiple,
                "InternetService": internet,
                "OnlineSecurity": security,
                "OnlineBackup": backup,
                "DeviceProtection": protection,
                "TechSupport": support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
            }

            with st.spinner("Analysing customer profile …"):
                result = predictor.predict(input_data)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-label">RISK ASSESSMENT</div>', unsafe_allow_html=True)

            r_left, r_mid, r_right = st.columns([1.2, 1, 1.4])

            with r_left:
                if result["prediction"] == "Churn":
                    st.markdown(
                        f"""
                        <div class="result-churn">
                            <div class="result-icon">🚨</div>
                            <div class="result-title">Likely to Churn</div>
                            <div style="color:#8b93b5;font-size:0.88rem;margin-top:0.4rem;">
                                This customer shows a high probability of leaving.
                                Consider a proactive retention offer.
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="result-retain">
                            <div class="result-icon">✅</div>
                            <div class="result-title">Likely to Stay</div>
                            <div style="color:#8b93b5;font-size:0.88rem;margin-top:0.4rem;">
                                This customer has a low churn risk.
                                Standard engagement recommended.
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            with r_mid:
                st.markdown(
                    build_probability_gauge_html(result["probability"], result["risk_level"]),
                    unsafe_allow_html=True,
                )

            with r_right:
                churn_pct  = result["probability"] * 100
                retain_pct = (1 - result["probability"]) * 100
                conf_pct   = result["confidence"] * 100

                st.markdown(
                    f"""
                    <div class="glass-card" style="height:100%;">
                        <div style="margin-bottom:1rem;">
                            <div style="display:flex;justify-content:space-between;font-size:0.85rem;">
                                <span style="color:#8b93b5;">P(Churn)</span>
                                <span style="color:#ff4f6e;font-weight:600;">{churn_pct:.1f}%</span>
                            </div>
                            <div class="prob-bar-track">
                                <div class="prob-bar-fill-churn" style="width:{churn_pct:.1f}%;"></div>
                            </div>
                        </div>
                        <div style="margin-bottom:1rem;">
                            <div style="display:flex;justify-content:space-between;font-size:0.85rem;">
                                <span style="color:#8b93b5;">P(Retain)</span>
                                <span style="color:#00e5a0;font-weight:600;">{retain_pct:.1f}%</span>
                            </div>
                            <div class="prob-bar-track">
                                <div class="prob-bar-fill-retain" style="width:{retain_pct:.1f}%;"></div>
                            </div>
                        </div>
                        <div style="display:flex;justify-content:space-between;font-size:0.85rem;margin-top:1.2rem;">
                            <span style="color:#8b93b5;">Confidence</span>
                            <span style="color:#e8eaf6;font-weight:600;">{conf_pct:.1f}%</span>
                        </div>
                        <div style="display:flex;justify-content:space-between;font-size:0.85rem;margin-top:6px;">
                            <span style="color:#8b93b5;">Risk Level</span>
                            <span class="risk-badge risk-badge-{result['risk_level'].lower()}">{result['risk_level']}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Download button
            st.markdown("<br>", unsafe_allow_html=True)
            st.download_button(
                label="📥  Download Prediction Report (CSV)",
                data=result_to_csv(result, input_data),
                file_name="churn_prediction_report.csv",
                mime="text/csv",
            )

            # Business recommendations
            st.markdown('<div class="section-label" style="margin-top:1.4rem;">BUSINESS RECOMMENDATIONS</div>', unsafe_allow_html=True)
            if result["prediction"] == "Churn":
                rec_html = """
                <div class="glass-card">
                    <div style="font-weight:600;color:#ffbb33;margin-bottom:0.8rem;">⚡ Retention Actions</div>
                    <ul style="color:#8b93b5;font-size:0.88rem;line-height:1.9;padding-left:1.2rem;margin:0;">
                        <li>Offer a <strong style="color:#e8eaf6;">15–20% discount</strong> on upgrading to a 1-year contract.</li>
                        <li>Provide a <strong style="color:#e8eaf6;">free 3-month trial</strong> of Tech Support or Online Security.</li>
                        <li>Assign a <strong style="color:#e8eaf6;">dedicated account manager</strong> to address service issues.</li>
                        <li>Send a personalised <strong style="color:#e8eaf6;">loyalty reward</strong> via the preferred payment channel.</li>
                    </ul>
                </div>
                """
            else:
                rec_html = """
                <div class="glass-card">
                    <div style="font-weight:600;color:#00e5a0;margin-bottom:0.8rem;">✅ Engagement Actions</div>
                    <ul style="color:#8b93b5;font-size:0.88rem;line-height:1.9;padding-left:1.2rem;margin:0;">
                        <li>Include this customer in <strong style="color:#e8eaf6;">referral programmes</strong> to grow revenue.</li>
                        <li>Upsell <strong style="color:#e8eaf6;">Streaming TV / Movies</strong> as premium add-ons.</li>
                        <li>Reward tenure milestones with <strong style="color:#e8eaf6;">loyalty benefits</strong>.</li>
                    </ul>
                </div>
                """
            st.markdown(rec_html, unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────────────────
    # PAGE: INSIGHTS (EDA Dashboard)
    # ─────────────────────────────────────────────────────────────────────────
    elif page == "📊  Insights":
        st.markdown(
            """
            <div class="hero-banner fade-in" style="padding:2rem 2.5rem;">
                <h1 style="font-size:2rem;">Exploratory Data Analysis</h1>
                <p>Visual deep-dive into the Telco Churn dataset — uncovering the patterns that drive our model.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if df is None:
            st.error("Dataset not found at `data/dataset.csv`.")
            st.stop()

        tab1, tab2, tab3 = st.tabs(["📈  Distribution", "📋  Contract & Charges", "🔗  Correlations"])

        with tab1:
            st.markdown('<div class="section-label">CHURN SPLIT & TENURE</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                st.pyplot(plot_churn_distribution(df), use_container_width=True)
            with c2:
                st.pyplot(plot_tenure_churn(df), use_container_width=True)

            st.markdown(
                """
                <div class="glass-card" style="margin-top:0.5rem;">
                    <div style="font-weight:600;color:#4f8fff;margin-bottom:0.5rem;">💡 Interpretation</div>
                    <div style="font-size:0.88rem;color:#8b93b5;line-height:1.7;">
                        The dataset has a ~26% churn rate — a meaningful but manageable imbalance.
                        Customers with <strong style="color:#e8eaf6;">tenure under 12 months</strong> form the bulk of churners,
                        underscoring the criticality of a strong onboarding experience.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with tab2:
            st.markdown('<div class="section-label">CONTRACT TYPE & MONTHLY CHARGES</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                st.pyplot(plot_contract_churn(df), use_container_width=True)
            with c2:
                st.pyplot(plot_monthly_charges(df), use_container_width=True)

            st.markdown(
                """
                <div class="glass-card" style="margin-top:0.5rem;">
                    <div style="font-weight:600;color:#4f8fff;margin-bottom:0.5rem;">💡 Interpretation</div>
                    <div style="font-size:0.88rem;color:#8b93b5;line-height:1.7;">
                        <strong style="color:#e8eaf6;">Month-to-month contracts</strong> drive the highest churn.
                        Customers paying <strong style="color:#e8eaf6;">higher monthly charges</strong> (Fiber optic) are more
                        likely to churn — suggesting a price-sensitivity issue worth addressing in retention offers.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with tab3:
            st.markdown('<div class="section-label">NUMERICAL FEATURE CORRELATIONS</div>', unsafe_allow_html=True)
            num_df = df.copy()
            num_df["Churn"] = num_df["Churn"].map({"Yes": 1, "No": 0}) if num_df["Churn"].dtype == object else num_df["Churn"]
            corr = num_df[["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "Churn"]].corr()

            fig, ax = _dark_fig((6, 4))
            sns.heatmap(
                corr, ax=ax, annot=True, fmt=".2f",
                cmap=sns.diverging_palette(240, 10, as_cmap=True),
                linewidths=0.5, linecolor="#1e2740",
                annot_kws={"size": 9, "color": "#e8eaf6"},
            )
            ax.set_title("Correlation Matrix", color="#e8eaf6", fontsize=11)
            ax.tick_params(colors="#8b93b5", labelsize=8)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)

            st.markdown(
                """
                <div class="glass-card" style="margin-top:0.5rem;">
                    <div style="font-weight:600;color:#4f8fff;margin-bottom:0.5rem;">💡 Interpretation</div>
                    <div style="font-size:0.88rem;color:#8b93b5;line-height:1.7;">
                        <strong style="color:#e8eaf6;">Tenure</strong> is the strongest negative predictor of churn — longer-tenured customers are much less likely to leave.
                        <strong style="color:#e8eaf6;">MonthlyCharges</strong> correlates positively with churn, reinforcing the price-sensitivity signal.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ─────────────────────────────────────────────────────────────────────────
    # PAGE: ABOUT
    # ─────────────────────────────────────────────────────────────────────────
    elif page == "ℹ️  About":
        st.markdown(
            """
            <div class="hero-banner fade-in" style="padding:2rem 2.5rem;">
                <h1 style="font-size:2rem;">About ChurnSense</h1>
                <p>End-to-end Data Science project developed for the Synent Technologies Internship, Task 9.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        a1, a2 = st.columns([1.6, 1])

        with a1:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="section-label">METHODOLOGY</div>
                    <div style="font-size:0.9rem;color:#8b93b5;line-height:1.8;">
                        <div style="margin-bottom:0.6rem;">
                            <strong style="color:#4f8fff;">1. Data Collection</strong> — Telco Customer Churn dataset (Kaggle, blastchar)
                        </div>
                        <div style="margin-bottom:0.6rem;">
                            <strong style="color:#4f8fff;">2. Data Cleaning</strong> — Coerced TotalCharges, dropped 11 null rows, removed customerID
                        </div>
                        <div style="margin-bottom:0.6rem;">
                            <strong style="color:#4f8fff;">3. EDA</strong> — Analysed contract, tenure, and charge distributions; identified key churn drivers
                        </div>
                        <div style="margin-bottom:0.6rem;">
                            <strong style="color:#4f8fff;">4. Feature Engineering</strong> — StandardScaler (numeric) + OneHotEncoder (categorical) via ColumnTransformer
                        </div>
                        <div style="margin-bottom:0.6rem;">
                            <strong style="color:#4f8fff;">5. Modelling</strong> — Random Forest (200 trees, max_depth=8, balanced class weights, n_jobs=-1)
                        </div>
                        <div style="margin-bottom:0.6rem;">
                            <strong style="color:#4f8fff;">6. Evaluation</strong> — Accuracy: 73% · ROC-AUC: 0.8346
                        </div>
                        <div>
                            <strong style="color:#4f8fff;">7. Deployment</strong> — Streamlit app with real-time inference + CSV export
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with a2:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="section-label">TECH STACK</div>
                    <div style="display:flex;flex-wrap:wrap;gap:8px;">
                        <span style="background:rgba(79,143,255,0.15);color:#4f8fff;border:1px solid rgba(79,143,255,0.3);border-radius:6px;padding:4px 10px;font-size:0.82rem;">Python 3.10</span>
                        <span style="background:rgba(79,143,255,0.15);color:#4f8fff;border:1px solid rgba(79,143,255,0.3);border-radius:6px;padding:4px 10px;font-size:0.82rem;">pandas</span>
                        <span style="background:rgba(79,143,255,0.15);color:#4f8fff;border:1px solid rgba(79,143,255,0.3);border-radius:6px;padding:4px 10px;font-size:0.82rem;">scikit-learn</span>
                        <span style="background:rgba(79,143,255,0.15);color:#4f8fff;border:1px solid rgba(79,143,255,0.3);border-radius:6px;padding:4px 10px;font-size:0.82rem;">matplotlib</span>
                        <span style="background:rgba(79,143,255,0.15);color:#4f8fff;border:1px solid rgba(79,143,255,0.3);border-radius:6px;padding:4px 10px;font-size:0.82rem;">seaborn</span>
                        <span style="background:rgba(79,143,255,0.15);color:#4f8fff;border:1px solid rgba(79,143,255,0.3);border-radius:6px;padding:4px 10px;font-size:0.82rem;">joblib</span>
                        <span style="background:rgba(0,212,255,0.15);color:#00d4ff;border:1px solid rgba(0,212,255,0.3);border-radius:6px;padding:4px 10px;font-size:0.82rem;">Streamlit</span>
                    </div>
                </div>
                <div class="glass-card" style="margin-top:1rem;">
                    <div class="section-label">AUTHOR</div>
                    <div style="font-size:0.9rem;">
                        <div style="font-weight:600;color:#e8eaf6;font-size:1rem;">Tarak Ram</div>
                        <div style="color:#8b93b5;margin-top:4px;">Data Science Intern</div>
                        <div style="color:#4f8fff;margin-top:4px;">Synent Technologies</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
