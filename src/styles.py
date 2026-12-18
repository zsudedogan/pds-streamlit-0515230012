"""Custom CSS styling and reusable UI helpers for a modern e-commerce BI dashboard."""

import streamlit as st

# Consistent color palette used across UI components and Matplotlib/Seaborn charts
PALETTE = {
    "primary": "#1E3A8A",       # Deep corporate navy/indigo
    "accent": "#2563EB",        # Crisp analytics blue
    "purchase": "#059669",      # Emerald green (Revenue = True)
    "no_purchase": "#64748B",   # Cool slate gray (Revenue = False)
    "warning": "#D97706",       # Amber for cautions/highlights
    "danger": "#DC2626",        # Crimson for error rate / negative highlight
    "surface": "#F8FAFC",       # Soft light slate surface
    "border": "#E2E8F0",        # Subtle card border
    "text": "#0F172A",          # Dark slate ink
    "muted": "#475569",         # Secondary body text
}


def inject_custom_css() -> None:
    """Inject refined fintech/e-commerce analytics dashboard styling."""
    st.markdown(
        f"""
        <style>
        /* Clean global typography and spacing */
        .block-container {{
            padding-top: 1.75rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }}

        /* Hero banner */
        .hero-card {{
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #1D4ED8 100%);
            color: #FFFFFF;
            padding: 1.75rem 2rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
        }}
        .hero-badge {{
            display: inline-block;
            background: rgba(255, 255, 255, 0.14);
            color: #E0E7FF;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
            border: 1px solid rgba(255, 255, 255, 0.2);
        }}
        .hero-title {{
            font-size: 1.95rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            line-height: 1.2;
            letter-spacing: -0.02em;
        }}
        .hero-subtitle {{
            font-size: 1.02rem;
            color: #CBD5E1;
            margin: 0;
            font-weight: 400;
        }}

        /* Section headers */
        .section-header {{
            font-size: 1.2rem;
            font-weight: 700;
            color: {PALETTE["text"]};
            margin-top: 1.25rem;
            margin-bottom: 0.5rem;
            padding-bottom: 0.35rem;
            border-bottom: 2px solid {PALETTE["border"]};
        }}

        /* Subtle info / insight boxes */
        .insight-card {{
            background-color: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 4px solid {PALETTE["accent"]};
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin-top: 0.6rem;
            margin-bottom: 1rem;
            color: {PALETTE["text"]};
            font-size: 0.94rem;
            line-height: 1.55;
        }}
        .insight-card strong {{
            color: {PALETTE["primary"]};
        }}

        .warning-card {{
            background-color: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 4px solid {PALETTE["warning"]};
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin: 0.75rem 0 1rem 0;
            color: #78350F;
            font-size: 0.93rem;
            line-height: 1.55;
        }}

        /* Metric cards refinement */
        div[data-testid="stMetric"] {{
            background-color: #FFFFFF;
            border: 1px solid {PALETTE["border"]};
            border-radius: 12px;
            padding: 0.9rem 1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }}
        div[data-testid="stMetric"] label {{
            color: {PALETTE["muted"]} !important;
            font-weight: 600 !important;
            font-size: 0.82rem !important;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }}
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {{
            color: {PALETTE["text"]} !important;
            font-weight: 700 !important;
        }}

        /* Tab bar styling */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.35rem;
            border-bottom: 1px solid {PALETTE["border"]};
            padding-bottom: 0.25rem;
        }}
        .stTabs [data-baseweb="tab"] {{
            height: 44px;
            padding: 0 1.05rem;
            border-radius: 8px 8px 0 0;
            font-weight: 600;
            font-size: 0.9rem;
            color: {PALETTE["muted"]};
        }}
        .stTabs [aria-selected="true"] {{
            background-color: #EFF6FF !important;
            color: {PALETTE["primary"]} !important;
        }}

        /* Prediction outcome banners */
        .pred-likely {{
            background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
            border: 1px solid #6EE7B7;
            border-left: 6px solid {PALETTE["purchase"]};
            border-radius: 12px;
            padding: 1.25rem 1.5rem;
            margin: 0.75rem 0 1rem 0;
        }}
        .pred-unlikely {{
            background: linear-gradient(135deg, #F8FAFC 0%, #E2E8F0 100%);
            border: 1px solid #CBD5E1;
            border-left: 6px solid {PALETTE["no_purchase"]};
            border-radius: 12px;
            padding: 1.25rem 1.5rem;
            margin: 0.75rem 0 1rem 0;
        }}
        .pred-title {{
            font-size: 1.45rem;
            font-weight: 800;
            margin: 0 0 0.25rem 0;
        }}
        .pred-sub {{
            font-size: 0.95rem;
            margin: 0;
            color: {PALETTE["muted"]};
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background-color: #F8FAFC;
            border-right: 1px solid {PALETTE["border"]};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_insight(title: str, body: str) -> None:
    """Render a clean analytics insight callout box."""
    st.markdown(
        f"""
        <div class="insight-card">
            <strong>{title}</strong><br/>{body}
        </div>
        """,
        unsafe_allow_html=True,
    )
