"""Online Shopping Purchase Prediction — Streamlit Classification Application.

Course: Programming for Data Science (Term Project)
Dataset: Online Shoppers Purchasing Intention Dataset (UCI ML Repository, ID 468)
"""

import streamlit as st

from src.data_loader import load_dataset
from src.modeling import DEFAULT_K, get_trained_artifacts
from src.styles import inject_custom_css
from src.tabs_eda import (
    render_tab_overview,
    render_tab_preprocessing,
    render_tab_visualization,
)
from src.tabs_ml import (
    render_tab_feature_importance,
    render_tab_model,
    render_tab_prediction,
)

st.set_page_config(
    page_title="Online Shopping Purchase Prediction",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_sidebar(n_rows: int, n_features: int, metrics: dict) -> None:
    """Render the persistent BI sidebar with dataset snapshot and model reliability metrics."""
    with st.sidebar:
        st.markdown("### 🛒 E-Commerce Analytics")
        st.caption("Programming for Data Science — Term Project")
        st.divider()

        st.markdown("#### Model Performance (Test Set)")
        st.caption(f"Leakage-free kNN Pipeline (`k = {DEFAULT_K}`)")
        s1, s2 = st.columns(2)
        s1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        s2.metric("Error Rate", f"{metrics['error_rate'] * 100:.2f}%")

        s3, s4 = st.columns(2)
        s3.metric("Precision", f"{metrics['precision'] * 100:.2f}%")
        s4.metric("Recall", f"{metrics['recall'] * 100:.2f}%")
        st.metric("F1-Score (Purchase)", f"{metrics['f1'] * 100:.2f}%")

        st.divider()
        st.markdown("#### Dataset Snapshot")
        st.markdown(
            f"""
            * **Sessions:** `{n_rows:,}`
            * **Predictors:** `{n_features}` (10 numeric, 7 categorical)
            * **Target:** `Revenue` (`True` / `False`)
            * **Split:** 80% Train / 20% Test (Stratified)
            * **Leakage Guard:** `Pipeline` + `ColumnTransformer`
            """
        )

        st.divider()
        st.markdown("#### Official Dataset Source")
        st.markdown(
            "[UCI ML Repository (ID: 468)](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)  \n"
            "Sakar & Kastro (2018) · [DOI](https://doi.org/10.24432/C5F88Q)"
        )


def main() -> None:
    """Entry point for the Online Shopping Purchase Prediction Streamlit dashboard."""
    inject_custom_css()

    # Load cached data & trained leakage-free pipelines
    df = load_dataset()
    artifacts = get_trained_artifacts()
    metrics = artifacts["metrics"]

    render_sidebar(n_rows=len(df), n_features=df.shape[1] - 1, metrics=metrics)

    # Executive Hero Header
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">E-Commerce Conversion Intelligence · Binary Classification</div>
            <h1 class="hero-title">Online Shopping Purchase Prediction</h1>
            <p class="hero-subtitle">
                Predicting Customer Purchase Intention Using Machine Learning — End-to-End Data Science Workflow
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "1. Data Overview",
            "2. Data Visualization",
            "3. Data Pre-processing",
            "4. Feature Importance & Selection",
            "5. Classification Model",
            "6. Make a Prediction",
        ]
    )

    with tab1:
        render_tab_overview(df)
    with tab2:
        render_tab_visualization(df)
    with tab3:
        render_tab_preprocessing(df, artifacts)
    with tab4:
        render_tab_feature_importance(df, artifacts)
    with tab5:
        render_tab_model(df, artifacts)
    with tab6:
        render_tab_prediction(df, artifacts)


if __name__ == "__main__":
    main()
