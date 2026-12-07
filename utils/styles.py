"""Custom dark-navy UI styling and KPI card helpers for the Streamlit dashboard."""

from __future__ import annotations

import streamlit as st


CUSTOM_CSS = """
<style>
    /* Global Dark Navy Canvas */
    .stApp {
        background-color: #0A1120;
        color: #E6EDF7;
    }

    section[data-testid="stSidebar"] {
        background-color: #0D172B;
        border-right: 1px solid #1E2D4A;
    }

    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] label {
        color: #CBD5E1;
    }

    /* Typography */
    h1, h2, h3, h4 {
        color: #F1F5F9 !important;
        font-weight: 600 !important;
        letter-spacing: -0.01em;
    }

    /* Hero Banner */
    .hero-header {
        background: linear-gradient(135deg, #0F1D36 0%, #13284A 100%);
        border: 1px solid rgba(0, 212, 255, 0.24);
        border-radius: 12px;
        padding: 1.4rem 1.75rem;
        margin-bottom: 1.25rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.35rem 0;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #94A3B8;
        margin: 0;
        line-height: 1.5;
    }

    /* KPI Cards */
    .kpi-card {
        background-color: #111C33;
        border: 1px solid #1E3252;
        border-top: 3px solid #00D4FF;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.75rem;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.80rem;
        color: #38BDF8;
        margin-top: 0.25rem;
    }

    /* Callout Banners */
    .info-banner {
        background-color: rgba(2, 132, 199, 0.14);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-left: 4px solid #00D4FF;
        border-radius: 8px;
        padding: 0.85rem 1.05rem;
        color: #E2E8F0;
        font-size: 0.90rem;
        margin: 0.75rem 0 1rem 0;
    }
    .disclaimer-banner {
        background-color: rgba(245, 158, 11, 0.10);
        border: 1px solid rgba(245, 158, 11, 0.35);
        border-left: 4px solid #F59E0B;
        border-radius: 8px;
        padding: 0.85rem 1.05rem;
        color: #FDE68A;
        font-size: 0.88rem;
        margin: 0.75rem 0 1rem 0;
    }

    /* Badges */
    .source-badge-real {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        background-color: rgba(16, 185, 129, 0.16);
        border: 1px solid rgba(16, 185, 129, 0.45);
        color: #6EE7B7;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .source-badge-synth {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        background-color: rgba(245, 158, 11, 0.16);
        border: 1px solid rgba(245, 158, 11, 0.45);
        color: #FCD34D;
        font-size: 0.76rem;
        font-weight: 600;
    }

    /* Buttons */
    .stButton > button[kind="primary"] {
        background-color: #0284C7;
        border: 1px solid #00D4FF;
        color: #FFFFFF;
        font-weight: 600;
        border-radius: 8px;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #0369A1;
        border-color: #38BDF8;
    }
</style>
"""


def inject_theme() -> None:
    """Inject custom dark navy CSS into the Streamlit page."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, subtext: str = "", accent: str = "#00D4FF") -> None:
    """Render a clean KPI card."""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top-color: {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
