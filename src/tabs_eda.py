"""Render functions for Tab 1 (Data Overview), Tab 2 (Visualization), and Tab 3 (Pre-processing)."""

from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.data_loader import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COL,
    build_feature_dictionary_df,
)
from src.styles import PALETTE, render_insight

# Apply clean Matplotlib/Seaborn defaults once
sns.set_theme(style="whitegrid", context="notebook")


def _style_axis(ax: plt.Axes) -> None:
    """Apply clean corporate BI styling to a Matplotlib axis."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# TAB 1 — DATA OVERVIEW
# ---------------------------------------------------------------------------
def render_tab_overview(df: pd.DataFrame) -> None:
    """Render Tab 1: Data Overview."""
    st.markdown('<div class="section-header">1. Business Context & Dataset Introduction</div>', unsafe_allow_html=True)

    intro_col, meta_col = st.columns([1.65, 1.0], gap="large")
    with intro_col:
        st.markdown(
            """
            **Online Shopping Purchase Prediction** analyzes real e-commerce clickstream sessions to predict
            whether an online store visitor will complete a purchase (**`Revenue = True`**) or leave without
            buying (**`Revenue = False`**).

            #### Why This Problem Matters Today
            Modern e-commerce businesses invest heavily in digital acquisition, yet most store visits do not end
            in a transaction. Predicting purchase intention in real time allows retailers and marketing teams to:
            * **Optimize digital marketing spend** by targeting high-intent shoppers with timely incentives rather than blanket discounts.
            * **Understand customer browsing behavior** across product, informational, and account pages.
            * **Improve website user experience (UX)** by spotting high bounce and exit friction points early.
            * **Increase conversion rates** and support measurable, data-driven merchandising decisions.

            #### What Each Row Represents
            Each of the **12,330 rows** represents a **single unique online shopping session** belonging to a
            different user recorded over a one-year period (structured to avoid bias toward a single campaign,
            holiday, or user profile).
            """
        )

    with meta_col:
        st.info(
            """
            **Dataset:** Online Shoppers Purchasing Intention Dataset  
            **Source:** [UCI Machine Learning Repository (ID: 468)](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)  
            **DOI:** [10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q)  
            **Citation:** Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset.* UCI ML Repository.  
            **Task:** Binary Classification (`Revenue`)
            """
        )

    # Key KPI cards
    n_rows, n_cols = df.shape
    total_missing = int(df.isnull().sum().sum())
    n_purchase = int((df[TARGET_COL] == True).sum())  # noqa: E712
    purchase_rate = n_purchase / n_rows * 100.0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Sessions (Rows)", f"{n_rows:,}")
    k2.metric("Predictive Variables", f"{n_cols - 1}")
    k3.metric("Target Variable", "Revenue")
    k4.metric("Missing Values", f"{total_missing}")
    k5.metric("Purchase Rate (True)", f"{purchase_rate:.2f}%")

    # Preview
    st.markdown('<div class="section-header">2. Dataset Preview & Dimensions</div>', unsafe_allow_html=True)
    preview_rows = st.slider("Number of sample rows to preview", min_value=5, max_value=50, value=10, step=5)
    st.dataframe(df.head(preview_rows), width="stretch")
    st.caption(
        f"Verified dimensions: **{n_rows:,} rows × {n_cols} columns** "
        f"(17 predictive variables: 10 numeric + 7 categorical; 1 binary target variable: `Revenue`)."
    )

    # Variable dictionary & missing values side by side
    st.markdown('<div class="section-header">3. Target Variable, Predictive Variables & Data Types</div>', unsafe_allow_html=True)
    schema_df = build_feature_dictionary_df(df)
    st.dataframe(schema_df, width="stretch", hide_index=True)

    render_insight(
        "Important Note on Encoded Categorical Columns:",
        "Although <code>OperatingSystems</code>, <code>Browser</code>, <code>Region</code>, and "
        "<code>TrafficType</code> are stored as integers (<code>int64</code>) in the CSV file, they represent "
        "anonymized <strong>nominal category codes</strong> rather than ordered numeric quantities. "
        "In our modeling pipeline, they are treated as categorical predictors alongside <code>Month</code>, "
        "<code>VisitorType</code>, and <code>Weekend</code>.",
    )

    # Descriptive statistics & missing value audit
    st.markdown('<div class="section-header">4. Descriptive Statistics & Missing-Value Summary</div>', unsafe_allow_html=True)
    stat_col, miss_col = st.columns([2.2, 1.0], gap="large")

    with stat_col:
        st.markdown("**Numeric Summary (`df.describe()`):**")
        st.dataframe(
            df[NUMERIC_FEATURES].describe().T.round(3),
            width="stretch",
        )

    with miss_col:
        st.markdown("**Missing Values per Column:**")
        miss_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Missing Count": df.isnull().sum().values,
                "Missing (%)": (df.isnull().mean().values * 100.0).round(2),
            }
        )
        st.dataframe(miss_df, width="stretch", hide_index=True, height=388)

    # Target class distribution & imbalance explanation
    st.markdown('<div class="section-header">5. Target Variable Distribution (`Revenue`) & Class Imbalance</div>', unsafe_allow_html=True)
    dist_col, chart_col = st.columns([1.0, 1.5], gap="large")

    counts = df[TARGET_COL].value_counts().reindex([False, True])
    pcts = (counts / len(df) * 100.0).round(2)
    dist_table = pd.DataFrame(
        {
            "Revenue Class": ["False (No Purchase)", "True (Purchase Completed)"],
            "Session Count": [int(counts[False]), int(counts[True])],
            "Share (%)": [float(pcts[False]), float(pcts[True])],
        }
    )

    with dist_col:
        st.dataframe(dist_table, width="stretch", hide_index=True)
        ratio = counts[False] / counts[True]
        st.markdown(
            f"""
            <div class="warning-card">
                <strong>Class Imbalance Detected ({ratio:.2f} : 1 Ratio)</strong><br/>
                <strong>{pcts[False]:.2f}%</strong> ({counts[False]:,}) of sessions did not result in a purchase,
                while only <strong>{pcts[True]:.2f}%</strong> ({counts[True]:,}) ended in a completed transaction.
                Because of this imbalance, a naive classifier predicting <code>False</code> for every session would
                still achieve <strong>{pcts[False]:.2f}% accuracy</strong> while catching 0% of actual buyers.
                Therefore, we must evaluate our model with Precision, Recall, F1-Score, and a Confusion Matrix in addition to Accuracy.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with chart_col:
        fig, ax = plt.subplots(figsize=(6.8, 3.8))
        labels = ["No Purchase\n(Revenue = False)", "Purchase\n(Revenue = True)"]
        colors = [PALETTE["no_purchase"], PALETTE["purchase"]]
        bars = ax.bar(labels, [counts[False], counts[True]], color=colors, width=0.52, edgecolor="none")
        ax.set_title("Session Distribution by Purchase Outcome (Revenue)", fontsize=12.5, fontweight="bold", pad=12)
        ax.set_ylabel("Number of Sessions", fontsize=10.5)
        ax.set_ylim(0, counts.max() * 1.18)
        _style_axis(ax)

        for bar, cnt, pct in zip(bars, [counts[False], counts[True]], [pcts[False], pcts[True]]):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + counts.max() * 0.025,
                f"{cnt:,} ({pct:.2f}%)",
                ha="center",
                va="bottom",
                fontsize=10.5,
                fontweight="bold",
                color=PALETTE["text"],
            )
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ---------------------------------------------------------------------------
# TAB 2 — DATA VISUALIZATION
# ---------------------------------------------------------------------------
def render_tab_visualization(df: pd.DataFrame) -> None:
    """Render Tab 2: Data Visualization with 3 interactive Matplotlib/Seaborn charts."""
    st.markdown(
        """
        Explore how numeric browsing metrics relate to customer purchasing behavior.
        You can interactively switch variables for every visualization; each interpretation below
        is calculated directly from the actual dataset statistics.
        """
    )

    plot_df = df.copy()
    plot_df["Outcome"] = plot_df[TARGET_COL].map({False: "No Purchase (False)", True: "Purchase (True)"})
    hue_palette = {
        "No Purchase (False)": PALETTE["no_purchase"],
        "Purchase (True)": PALETTE["purchase"],
    }

    # --- A. SCATTER PLOT ---
    st.markdown('<div class="section-header">A. Scatter Plot — Relationship Between Two Numeric Variables</div>', unsafe_allow_html=True)
    sc1, sc2 = st.columns(2)
    with sc1:
        x_var = st.selectbox(
            "Select X-axis variable",
            options=NUMERIC_FEATURES,
            index=NUMERIC_FEATURES.index("ExitRates"),
            key="scatter_x",
        )
    with sc2:
        y_var = st.selectbox(
            "Select Y-axis variable",
            options=NUMERIC_FEATURES,
            index=NUMERIC_FEATURES.index("PageValues"),
            key="scatter_y",
        )

    fig_sc, ax_sc = plt.subplots(figsize=(9.5, 4.6))
    sns.scatterplot(
        data=plot_df,
        x=x_var,
        y=y_var,
        hue="Outcome",
        palette=hue_palette,
        alpha=0.52,
        s=28,
        edgecolor="none",
        ax=ax_sc,
    )
    ax_sc.set_title(f"{y_var} vs. {x_var} Colored by Purchase Outcome (Revenue)", fontsize=13, fontweight="bold", pad=12)
    ax_sc.set_xlabel(x_var, fontsize=11)
    ax_sc.set_ylabel(y_var, fontsize=11)
    ax_sc.legend(title="Session Outcome", frameon=True, facecolor="white", edgecolor="#E2E8F0")
    _style_axis(ax_sc)
    fig_sc.tight_layout()
    st.pyplot(fig_sc)
    plt.close(fig_sc)

    # Dynamic real-data interpretation for Scatter Plot
    r_val = float(df[x_var].corr(df[y_var]))
    x_false_mean = float(df.loc[~df[TARGET_COL], x_var].mean())
    x_true_mean = float(df.loc[df[TARGET_COL], x_var].mean())
    y_false_mean = float(df.loc[~df[TARGET_COL], y_var].mean())
    y_true_mean = float(df.loc[df[TARGET_COL], y_var].mean())
    corr_strength = (
        "strong" if abs(r_val) >= 0.6 else ("moderate" if abs(r_val) >= 0.3 else "weak")
    )
    corr_dir = "positive" if r_val >= 0 else "negative"

    render_insight(
        "Chart Interpretation (Scatter Plot):",
        f"This scatter plot compares <strong>{x_var}</strong> against <strong>{y_var}</strong> across all 12,330 sessions, "
        f"color-coded by whether a purchase occurred (Pearson <em>r</em> = <strong>{r_val:.3f}</strong>, a {corr_strength} {corr_dir} linear relationship). "
        f"In the actual data, purchasing sessions average <strong>{x_true_mean:.3f}</strong> for <code>{x_var}</code> and "
        f"<strong>{y_true_mean:.3f}</strong> for <code>{y_var}</code>, compared to <strong>{x_false_mean:.3f}</strong> and "
        f"<strong>{y_false_mean:.3f}</strong> for non-purchasing sessions. "
        f"Notice how purchasing sessions cluster in a distinct behavioral region (e.g., higher engagement / page value and lower exit friction), "
        f"which provides clear geometric separation that a distance-based classifier like k-Nearest Neighbors can leverage.",
    )

    # --- B. HISTOGRAM ---
    st.markdown('<div class="section-header">B. Histogram — Distribution & Skewness of a Numeric Variable</div>', unsafe_allow_html=True)
    h1, h2 = st.columns([2, 1])
    with h1:
        hist_var = st.selectbox(
            "Select numeric variable for distribution analysis",
            options=NUMERIC_FEATURES,
            index=NUMERIC_FEATURES.index("ProductRelated_Duration"),
            key="hist_var",
        )
    with h2:
        n_bins = st.slider("Number of histogram bins", min_value=15, max_value=60, value=35, step=5)

    series = df[hist_var]
    skew_val = float(series.skew())
    med_val = float(series.median())
    mean_val = float(series.mean())
    p95_val = float(series.quantile(0.95))
    zero_pct = float((series == 0).mean() * 100.0)

    fig_h, ax_h = plt.subplots(figsize=(9.5, 4.4))
    sns.histplot(
        data=df,
        x=hist_var,
        bins=n_bins,
        kde=True,
        color=PALETTE["accent"],
        edgecolor="white",
        alpha=0.72,
        ax=ax_h,
    )
    ax_h.axvline(mean_val, color=PALETTE["danger"], linestyle="--", linewidth=1.8, label=f"Mean: {mean_val:.2f}")
    ax_h.axvline(med_val, color=PALETTE["purchase"], linestyle="-", linewidth=1.8, label=f"Median: {med_val:.2f}")
    ax_h.set_title(f"Distribution of {hist_var} Across All 12,330 Sessions", fontsize=13, fontweight="bold", pad=12)
    ax_h.set_xlabel(hist_var, fontsize=11)
    ax_h.set_ylabel("Session Frequency", fontsize=11)
    ax_h.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0")
    _style_axis(ax_h)
    fig_h.tight_layout()
    st.pyplot(fig_h)
    plt.close(fig_h)

    skew_label = (
        "heavily right-skewed" if skew_val > 1.0
        else ("moderately right-skewed" if skew_val > 0.5 else "relatively symmetric")
    )
    render_insight(
        "Chart Interpretation (Histogram):",
        f"This histogram with a kernel density curve shows the overall distribution of <strong>{hist_var}</strong> across all sessions. "
        f"The distribution is <strong>{skew_label}</strong> (skewness = <strong>{skew_val:.2f}</strong>), with a median of "
        f"<strong>{med_val:.2f}</strong>, a higher mean of <strong>{mean_val:.2f}</strong> pulled upward by a long right tail "
        f"(95th percentile = <strong>{p95_val:.2f}</strong>, maximum = <strong>{series.max():.2f}</strong>), and "
        f"<strong>{zero_pct:.1f}%</strong> of sessions equal to zero. "
        f"Because extreme right-tail values span orders of magnitude compared to rate variables like <code>BounceRates</code> (0–0.20), "
        f"feature standardization is critical before training distance-based classifiers such as kNN.",
    )

    # --- C. BOX PLOT ---
    st.markdown('<div class="section-header">C. Box Plot — Numeric Comparison Across Purchase Classes (Revenue)</div>', unsafe_allow_html=True)
    box_var = st.selectbox(
        "Select numeric variable to compare across Revenue classes",
        options=NUMERIC_FEATURES,
        index=NUMERIC_FEATURES.index("PageValues"),
        key="box_var",
    )

    fig_b, ax_b = plt.subplots(figsize=(9.5, 4.4))
    sns.boxplot(
        data=plot_df,
        x="Outcome",
        y=box_var,
        hue="Outcome",
        palette=hue_palette,
        legend=False,
        width=0.45,
        fliersize=3.2,
        flierprops={"markerfacecolor": "#94A3B8", "markeredgecolor": "none", "alpha": 0.45},
        ax=ax_b,
    )
    ax_b.set_title(f"{box_var} Comparison: Non-Purchasing vs. Purchasing Sessions", fontsize=13, fontweight="bold", pad=12)
    ax_b.set_xlabel("Purchase Outcome (Revenue)", fontsize=11)
    ax_b.set_ylabel(box_var, fontsize=11)
    _style_axis(ax_b)
    fig_b.tight_layout()
    st.pyplot(fig_b)
    plt.close(fig_b)

    # Compute exact class medians, IQRs, and outlier counts
    s_false = df.loc[~df[TARGET_COL], box_var]
    s_true = df.loc[df[TARGET_COL], box_var]
    med_f, med_t = float(s_false.median()), float(s_true.median())
    mean_f, mean_t = float(s_false.mean()), float(s_true.mean())
    q1, q3 = float(df[box_var].quantile(0.25)), float(df[box_var].quantile(0.75))
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    n_outliers = int((df[box_var] > upper_fence).sum())
    pct_outliers = n_outliers / len(df) * 100.0
    direction_text = "higher" if mean_t > mean_f else "lower"

    render_insight(
        "Chart Interpretation (Box Plot):",
        f"This box plot contrasts the spread, median, and extreme values of <strong>{box_var}</strong> between "
        f"<code>Revenue = False</code> and <code>Revenue = True</code> sessions. "
        f"Purchasing sessions show a noticeably <strong>{direction_text}</strong> typical level "
        f"(median <strong>{med_t:.3f}</strong>, mean <strong>{mean_t:.3f}</strong>) than non-purchasing sessions "
        f"(median <strong>{med_f:.3f}</strong>, mean <strong>{mean_f:.3f}</strong>), while <strong>{n_outliers:,}</strong> sessions "
        f"(<strong>{pct_outliers:.1f}%</strong>) lie above the upper IQR fence ({upper_fence:.3f}). "
        f"Rather than measurement errors, many of these upper-tail points represent genuinely engaged shoppers, "
        f"indicating that <code>{box_var}</code> carries strong discriminative signal for predicting purchase intention.",
    )


# ---------------------------------------------------------------------------
# TAB 3 — DATA PRE-PROCESSING
# ---------------------------------------------------------------------------
def render_tab_preprocessing(df: pd.DataFrame, artifacts: Dict[str, Any]) -> None:
    """Render Tab 3: Data Pre-processing with before/after views, scale check, and leakage prevention."""
    st.markdown(
        """
        Before training a classification model, raw session data must be audited and transformed carefully.
        Below we apply five structured pre-processing analyses and transformations, showing the **exact data before and after**
        each operation while strictly preventing **data leakage**.
        """
    )

    # Data Leakage Prevention Callout
    st.markdown(
        """
        <div class="warning-card">
            <strong>Data Leakage Prevention Architecture (Critical Rule):</strong><br/>
            Exploratory diagnostics (missing-value counts, correlation heatmap, IQR inspection) are performed to understand the data.
            However, <strong>every data-dependent transformation</strong> (<code>StandardScaler</code> mean/std and
            <code>OneHotEncoder</code> categories) is fitted <strong>strictly on the 80% training set (9,864 rows)</strong>
            inside a scikit-learn <code>Pipeline</code> + <code>ColumnTransformer</code>, and then applied unchanged to the
            20% held-out test set (2,466 rows) and to live user inputs in Tab 6.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- A. MISSING VALUE ANALYSIS ---
    st.markdown('<div class="section-header">A. Missing Value Analysis</div>', unsafe_allow_html=True)
    missing_counts = df.isnull().sum()
    total_missing = int(missing_counts.sum())

    m_col1, m_col2 = st.columns([1.15, 1.5], gap="large")
    with m_col1:
        st.metric("Total Missing Cells Detected", f"{total_missing} / {df.size:,}")
        st.success(
            "Explicit finding: The original UCI Online Shoppers dataset contains **0 missing values** across all "
            "18 columns and 12,330 rows. Therefore, no imputation is required, and no artificial missing values were injected."
        )
    with m_col2:
        before_after_miss = pd.DataFrame(
            {
                "Audit Stage": ["Before Pre-processing (Raw CSV)", "After Audit (Retained Unchanged)"],
                "Rows": [len(df), len(df)],
                "Columns": [df.shape[1], df.shape[1]],
                "Missing Values": [total_missing, total_missing],
                "Action Taken": ["Verified via df.isnull().sum()", "No imputation needed (0% missing)"],
            }
        )
        st.dataframe(before_after_miss, width="stretch", hide_index=True)

    # --- B. CORRELATION ANALYSIS ---
    st.markdown('<div class="section-header">B. Correlation Analysis (Numeric Variables)</div>', unsafe_allow_html=True)
    corr_matrix = df[NUMERIC_FEATURES].corr()

    hm_col, pair_col = st.columns([1.65, 1.0], gap="large")
    with hm_col:
        fig_corr, ax_corr = plt.subplots(figsize=(8.6, 6.2))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        sns.heatmap(
            corr_matrix,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            vmin=-1,
            vmax=1,
            linewidths=0.6,
            cbar_kws={"shrink": 0.8},
            ax=ax_corr,
        )
        ax_corr.set_title("Pearson Correlation Heatmap (10 Numeric Predictors)", fontsize=12.5, fontweight="bold", pad=12)
        plt.xticks(rotation=35, ha="right", fontsize=9.5)
        plt.yticks(rotation=0, fontsize=9.5)
        fig_corr.tight_layout()
        st.pyplot(fig_corr)
        plt.close(fig_corr)

    with pair_col:
        st.markdown("**Strongly Correlated Pairs (`|r| ≥ 0.40`):**")
        pairs = []
        for i in range(len(NUMERIC_FEATURES)):
            for j in range(i + 1, len(NUMERIC_FEATURES)):
                r = float(corr_matrix.iloc[i, j])
                if abs(r) >= 0.40:
                    pairs.append(
                        {
                            "Feature 1": NUMERIC_FEATURES[i],
                            "Feature 2": NUMERIC_FEATURES[j],
                            "Pearson r": round(r, 4),
                        }
                    )
        pairs_df = pd.DataFrame(pairs).sort_values("Pearson r", ascending=False)
        st.dataframe(pairs_df, width="stretch", hide_index=True)

        render_insight(
            "Redundancy & Feature Insight:",
            "Two pairs stand out with very high positive correlation: <strong>BounceRates & ExitRates (r = 0.913)</strong> "
            "and <strong>ProductRelated & ProductRelated_Duration (r = 0.861)</strong>. "
            "A bounced session automatically exits on the landing page, creating structural overlap between bounce and exit rates, "
            "while viewing more product pages naturally increases total browsing time. "
            "We retain all 17 predictors in the baseline pipeline so Tab 4 can quantify each feature's contribution objectively, "
            "and we test a reduced top-feature subset in Tab 4 without data leakage.",
        )

    # --- C. CATEGORICAL ENCODING ---
    st.markdown('<div class="section-header">C. Categorical Encoding (`OneHotEncoder`)</div>', unsafe_allow_html=True)
    st.markdown(
        """
        **Why Categorical Encoding Is Required:**  
        Distance-based algorithms like **k-Nearest Neighbors (kNN)** compute Euclidean distances on numbers and cannot
        process text strings (`Month`, `VisitorType`) directly. Moreover, integer-coded attributes
        (`OperatingSystems`, `Browser`, `Region`, `TrafficType`) are **nominal IDs**, not numeric magnitudes—treating
        `Region = 9` as numerically "larger" than `Region = 1` would distort distances.  
        We apply **`OneHotEncoder(handle_unknown='ignore')`** fitted on the training set only so unseen categories
        at prediction time are safely ignored without crashing.
        """
    )

    X_train = artifacts["X_train"]
    ohe_sample = artifacts["X_train_ohe_sample"]
    before_cat, after_cat = st.columns([1.0, 1.35], gap="large")
    with before_cat:
        st.markdown(f"**Before Encoding** (`{len(CATEGORICAL_FEATURES)}` categorical columns, first 6 training rows):")
        st.dataframe(X_train[CATEGORICAL_FEATURES].head(6).reset_index(drop=True), width="stretch")
    with after_cat:
        st.markdown(
            f"**After `OneHotEncoder(handle_unknown='ignore')`** "
            f"(`{ohe_sample.shape[1]}` binary indicator columns — showing first 10 encoded columns):"
        )
        st.dataframe(ohe_sample.iloc[:, :10].astype(int), width="stretch")
    st.caption(
        f"Total model input width after combining 10 scaled numeric features + {ohe_sample.shape[1]} one-hot encoded "
        f"categorical indicators = **{artifacts['total_encoded_features']} features**."
    )

    # --- D. FEATURE SCALING & SCALE CHECK ---
    st.markdown('<div class="section-header">D. Scale Check & Feature Standardization (`StandardScaler`)</div>', unsafe_allow_html=True)

    raw_stats = X_train[NUMERIC_FEATURES].agg(["min", "mean", "std", "max"]).T.round(3)
    scaled_stats = artifacts["X_train_scaled_num"].agg(["min", "mean", "std", "max"]).T.round(3)

    sc_before, sc_after = st.columns(2, gap="large")
    with sc_before:
        st.markdown("**Before Scaling — Training Numeric Ranges:**")
        st.dataframe(raw_stats, width="stretch")
    with sc_after:
        st.markdown("**After `StandardScaler` (Fitted on Training Set Only):**")
        st.dataframe(scaled_stats, width="stretch")

    # Visual before/after comparison on 4 key features with vastly different scales
    compare_cols = ["BounceRates", "ExitRates", "PageValues", "ProductRelated_Duration"]
    fig_sc, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    sns.boxplot(data=X_train[compare_cols], ax=ax_l, color=PALETTE["no_purchase"], fliersize=2)
    ax_l.set_title("Before Scaling (Raw Units — Log Scale Needed to See Rates)", fontsize=10.5, fontweight="bold")
    ax_l.set_ylabel("Raw Value")
    ax_l.tick_params(axis="x", rotation=22)
    _style_axis(ax_l)

    sns.boxplot(data=artifacts["X_train_scaled_num"][compare_cols], ax=ax_r, color=PALETTE["accent"], fliersize=2)
    ax_r.set_title("After StandardScaler (Zero Mean, Unit Variance)", fontsize=10.5, fontweight="bold")
    ax_r.set_ylabel("Standardized z-score")
    ax_r.set_ylim(-3, 8)
    ax_r.tick_params(axis="x", rotation=22)
    _style_axis(ax_r)

    fig_sc.tight_layout()
    st.pyplot(fig_sc)
    plt.close(fig_sc)

    render_insight(
        "Scale Check Decision (Required for Tab 5 kNN Model):",
        "<strong>Decision: Standardization IS strictly required.</strong> "
        "Before scaling, <code>ProductRelated_Duration</code> ranges from <strong>0 to 63,973.5 seconds</strong> (std ≈ 1,914), "
        "whereas <code>BounceRates</code> and <code>ExitRates</code> lie strictly between <strong>0.00 and 0.20</strong> (std ≈ 0.05)—a "
        "scale ratio exceeding <strong>300,000×</strong>. Because Tab 5 uses <strong>k-Nearest Neighbors (kNN)</strong>, which relies on "
        "Euclidean distance, unscaled duration values would completely dominate distance calculations and silence bounce/exit rate signals. "
        "Applying <code>StandardScaler()</code> inside our scikit-learn <code>Pipeline</code> rescales every numeric feature to mean = 0 and "
        "std = 1 using training-set statistics only.",
    )

    # --- E. OUTLIER ANALYSIS ---
    st.markdown('<div class="section-header">E. Outlier Analysis (IQR Method)</div>', unsafe_allow_html=True)
    iqr_rows = []
    for col in NUMERIC_FEATURES:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        out_mask = (df[col] < lower) | (df[col] > upper)
        out_count = int(out_mask.sum())
        out_purchase_rate = (
            float(df.loc[out_mask, TARGET_COL].mean() * 100.0) if out_count > 0 else 0.0
        )
        iqr_rows.append(
            {
                "Numeric Variable": col,
                "Q1 (25%)": round(q1, 3),
                "Q3 (75%)": round(q3, 3),
                "IQR": round(iqr, 3),
                "Upper Fence": round(upper, 3),
                "Outlier Count": out_count,
                "Outliers (%)": round(out_count / len(df) * 100.0, 2),
                "Purchase Rate in Outliers (%)": round(out_purchase_rate, 2),
            }
        )
    iqr_df = pd.DataFrame(iqr_rows)
    st.dataframe(iqr_df, width="stretch", hide_index=True)

    render_insight(
        "Outlier Handling Decision (Why We Keep Genuine High-Value Sessions):",
        "IQR thresholds flag many right-tail sessions—for instance, <strong>PageValues</strong> has <strong>2,730</strong> "
        "sessions above its upper fence (0.00), yet over <strong>57%</strong> of those sessions result in a completed purchase! "
        "Similarly, long <code>ProductRelated_Duration</code> visits represent real shoppers comparing products before checkout, not sensor errors. "
        "Automatically deleting IQR outliers would discard our strongest buying signals and distort real-world prediction; therefore, "
        "we <strong>retain all observations</strong> and rely on <code>StandardScaler</code> inside the pipeline to keep numeric magnitudes balanced.",
    )
