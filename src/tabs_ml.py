"""Render functions for Tab 4 (Feature Importance), Tab 5 (kNN Model), and Tab 6 (Prediction)."""

from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.data_loader import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    MONTH_ORDER,
    NUMERIC_FEATURES,
)
from src.modeling import DEFAULT_K, RANDOM_STATE, TEST_SIZE
from src.styles import PALETTE, render_insight


def _style_axis(ax: plt.Axes, grid_axis: str = "x") -> None:
    """Apply clean corporate BI styling to a Matplotlib axis."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# TAB 4 — FEATURE IMPORTANCE & SELECTION
# ---------------------------------------------------------------------------
def render_tab_feature_importance(df: pd.DataFrame, artifacts: Dict[str, Any]) -> None:
    """Render Tab 4: Random Forest Feature Importance (Training Data Only)."""
    st.markdown(
        '<div class="section-header">1. Methodology — Training-Set-Only Random Forest Feature Importance</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        To identify which customer session attributes contribute most strongly to purchase prediction,
        we fit a **`RandomForestClassifier(n_estimators=200, random_state={RANDOM_STATE})`** inside a
        `Pipeline` with our `ColumnTransformer` (`StandardScaler` + `OneHotEncoder(handle_unknown='ignore')`).
        * **Zero Data Leakage:** Feature importances are computed strictly on the **80% stratified training set
          ({len(artifacts['X_train']):,} sessions)**—the 20% test set is never touched during importance estimation.
        * **Why Random Forest Importance Fits This Dataset:** Our dataset contains both skewed continuous metrics
          and multi-level categorical codes; tree-based Gini impurity reduction naturally captures non-linear
          thresholds and interactions across all **{artifacts['total_encoded_features']} transformed features**.
        """
    )

    encoded_df = artifacts["encoded_importance_df"]
    grouped_df = artifacts["grouped_importance_df"]

    view_mode = st.radio(
        "Select feature importance view:",
        options=[
            "Transformed Encoded Features (Exact ColumnTransformer Outputs)",
            "Aggregated by Original 17 Variables (Sum of Encoded Levels)",
        ],
        horizontal=True,
    )

    st.markdown('<div class="section-header">2. Feature Importance Ranking & Horizontal Bar Chart</div>', unsafe_allow_html=True)

    if view_mode.startswith("Transformed"):
        top_n = st.slider("Number of top transformed features to display on chart", 10, 25, 15, step=5)
        plot_data = encoded_df.head(top_n).iloc[::-1]
        label_col = "Encoded Feature"
        table_data = encoded_df
        chart_title = f"Top {top_n} Most Important Transformed Features (Training Set Only)"
    else:
        plot_data = grouped_df.iloc[::-1]
        label_col = "Original Variable"
        table_data = grouped_df
        chart_title = "Aggregated Feature Importance Across All 17 Original Predictors (Training Set Only)"

    chart_col, table_col = st.columns([1.45, 1.0], gap="large")
    with chart_col:
        fig, ax = plt.subplots(figsize=(8.0, 5.6))
        colors = [
            PALETTE["primary"] if i >= len(plot_data) - 3 else PALETTE["accent"]
            for i in range(len(plot_data))
        ]
        bars = ax.barh(plot_data[label_col], plot_data["Importance"], color=colors, height=0.68)
        ax.set_title(chart_title, fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("Mean Decrease in Impurity (Feature Importance)", fontsize=10.5)
        ax.set_xlim(0, plot_data["Importance"].max() * 1.18)
        _style_axis(ax, grid_axis="x")

        for bar, val in zip(bars, plot_data["Importance"]):
            ax.text(
                val + plot_data["Importance"].max() * 0.015,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.4f} ({val * 100:.1f}%)",
                va="center",
                ha="left",
                fontsize=8.8,
                color=PALETTE["text"],
                fontweight="bold",
            )
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with table_col:
        st.markdown("**Sorted Feature Importance Table (Descending):**")
        st.dataframe(table_data, width="stretch", hide_index=True, height=460)

    # Most & least important highlights
    top3 = encoded_df.head(3)
    bottom5 = encoded_df.tail(5)
    m_col, l_col = st.columns(2, gap="large")
    with m_col:
        st.markdown("**Top 5 Most Important Transformed Features:**")
        st.dataframe(encoded_df.head(5), width="stretch", hide_index=True)
    with l_col:
        st.markdown("**5 Least Important Transformed Features:**")
        st.dataframe(bottom5, width="stretch", hide_index=True)

    # Meaningful interpretation connected to Tab 2
    t1_name, t1_pct = top3.iloc[0]["Encoded Feature"], top3.iloc[0]["Importance (%)"]
    t2_name, t2_pct = top3.iloc[1]["Encoded Feature"], top3.iloc[1]["Importance (%)"]
    t3_name, t3_pct = top3.iloc[2]["Encoded Feature"], top3.iloc[2]["Importance (%)"]
    nov_row = encoded_df.loc[encoded_df["Encoded Feature"] == "Month_Nov"]
    nov_pct = float(nov_row["Importance (%)"].iloc[0]) if not nov_row.empty else 0.0

    render_insight(
        "Interpretation & Connection to Tab 2 Visualizations:",
        f"<strong>1. Dominant Purchase Signals:</strong> <code>{t1_name}</code> leads decisively with "
        f"<strong>{t1_pct:.2f}%</strong> of total importance, followed by <code>{t2_name}</code> (<strong>{t2_pct:.2f}%</strong>) "
        f"and <code>{t3_name}</code> (<strong>{t3_pct:.2f}%</strong>). Together with <code>ProductRelated</code>, "
        f"<code>Administrative_Duration</code>, and <code>BounceRates</code>, browsing-intent and product-engagement metrics "
        f"explain the majority of purchasing decisions.<br/>"
        f"<strong>2. Alignment with Tab 2 Charts:</strong> This directly confirms our Tab 2 Box Plot and Scatter Plot findings, "
        f"where purchasing sessions exhibited dramatically higher <code>PageValues</code> (median 16.76 vs. 0.00) and less than half "
        f"the <code>ExitRates</code> (mean 0.020 vs. 0.047) of non-purchasing sessions.<br/>"
        f"<strong>3. Real-World E-Commerce Sense:</strong> Among categorical levels, <code>Month_Nov</code> "
        f"(<strong>{nov_pct:.2f}%</strong>) stands out—matching the November holiday/Black Friday conversion surge (25.35% purchase rate)—"
        f"whereas rare technical identifiers like <code>TrafficType_12</code> and <code>Browser_9</code> contribute nearly zero signal.",
    )

    # Leakage-free feature selection comparison + PCA note
    st.markdown('<div class="section-header">3. Leakage-Free Feature Selection Comparison & PCA Decision</div>', unsafe_allow_html=True)
    comp_df = artifacts["feature_comparison_df"]
    st.dataframe(comp_df, width="stretch", hide_index=True)

    full_acc = float(comp_df.iloc[0]["Test Accuracy"])
    topk_acc = float(comp_df.iloc[1]["Test Accuracy"])
    full_f1 = float(comp_df.iloc[0]["F1-Score (Purchase)"])
    topk_f1 = float(comp_df.iloc[1]["F1-Score (Purchase)"])

    st.markdown(
        f"""
        * **Top-6 vs. Full 17 Predictors (kNN, `k={DEFAULT_K}`, Leakage-Free):** Using only the top 6 original
          features ranked on the training set yields **Test Accuracy = {topk_acc:.2%}** (F1 = **{topk_f1:.2%}**)
          versus **Test Accuracy = {full_acc:.2%}** (F1 = **{full_f1:.2%}**) with all 17 predictors.
          Notably, removing high-dimensional sparse one-hot columns (Region/Browser/TrafficType codes) can sharpen
          Euclidean neighborhoods in kNN; however, we retain all 17 predictors in our main Tab 5 & Tab 6 pipeline
          so the interactive prediction tool captures complete session context (including seasonality such as `Month`
          and `VisitorType`) as required.
        * **Why PCA Is Not Applied:** Principal Component Analysis (PCA) transforms variables into abstract linear
          combinations, which would hurt business interpretability (stakeholders want to know how `PageValues`,
          `ExitRates`, and `ProductRelated` affect conversion) and is unnecessary here because 75 features remain
          fast and manageable for kNN.
        """
    )


# ---------------------------------------------------------------------------
# TAB 5 — CLASSIFICATION MODEL
# ---------------------------------------------------------------------------
def render_tab_model(df: pd.DataFrame, artifacts: Dict[str, Any]) -> None:
    """Render Tab 5: Leakage-Free k-Nearest Neighbors (kNN) Classification Model."""
    metrics = artifacts["metrics"]
    X_train = artifacts["X_train"]
    X_test = artifacts["X_test"]
    y_train = artifacts["y_train"]
    y_test = artifacts["y_test"]

    st.markdown('<div class="section-header">1. Algorithm Choice — k-Nearest Neighbors (kNN)</div>', unsafe_allow_html=True)
    algo_col, pipe_col = st.columns([1.4, 1.0], gap="large")

    with algo_col:
        st.markdown(
            f"""
            **What is kNN & How Does It Work?**  
            **k-Nearest Neighbors (`KNeighborsClassifier`)** is a non-parametric, instance-based classification
            algorithm. Given a new shopping session, kNN computes the Euclidean distance between that session and
            every session in the training set, finds the **`k = {DEFAULT_K}` closest historical sessions**, and
            predicts the majority class (while estimating class probability as the proportion of neighbors that
            completed a purchase).

            **Why kNN Fits This Task:**
            * Customer browsing journeys follow localized behavioral patterns (e.g., high `PageValues` + low `ExitRates`
              + extended product browsing) without requiring strict linear decision boundaries.
            * It produces intuitive neighborhood-based probability estimates for live Tab 6 predictions.

            **Why Feature Scaling Is Essential for kNN:**  
            Because Euclidean distance squares raw coordinate differences, unscaled `ProductRelated_Duration`
            (0–63,973 s) would overwhelm `BounceRates` and `ExitRates` (0–0.20). Fitting `StandardScaler` inside
            a `Pipeline` ensures every numeric feature contributes on an equal footing.
            """
        )

    with pipe_col:
        st.markdown("**Leakage-Free Pipeline Architecture:**")
        st.code(
            f"""X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size={TEST_SIZE},
    random_state={RANDOM_STATE}, stratify=y
)

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", KNeighborsClassifier(n_neighbors={DEFAULT_K})),
])

model.fit(X_train, y_train)   # Training data ONLY
y_pred = model.predict(X_test)""",
            language="python",
        )
        st.caption(
            f"Stratified split: **{len(X_train):,} training rows** ({y_train.mean()*100:.2f}% True) | "
            f"**{len(X_test):,} test rows** ({y_test.mean()*100:.2f}% True)."
        )

    # --- Evaluation Metrics Cards ---
    st.markdown('<div class="section-header">2. Held-Out Test Set Performance Metrics</div>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Test Accuracy",
        f"{metrics['accuracy'] * 100:.2f}%",
        delta=f"+{(metrics['accuracy'] - metrics['majority_baseline']) * 100:.2f}% vs baseline",
    )
    c2.metric("Test Error Rate (1 - Acc)", f"{metrics['error_rate'] * 100:.2f}%")
    c3.metric("Precision (Purchase)", f"{metrics['precision'] * 100:.2f}%")
    c4.metric("Recall (Purchase)", f"{metrics['recall'] * 100:.2f}%")
    c5.metric("F1-Score (Purchase)", f"{metrics['f1'] * 100:.2f}%")

    # Confusion Matrix + Plain-English Metric Explanations
    cm_col, exp_col = st.columns([1.15, 1.35], gap="large")
    cm = metrics["cm"]
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    with cm_col:
        fig_cm, ax_cm = plt.subplots(figsize=(5.4, 4.4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            linewidths=1.2,
            linecolor="white",
            annot_kws={"size": 13, "weight": "bold"},
            xticklabels=["Pred: No Purchase", "Pred: Purchase"],
            yticklabels=["Actual: No Purchase", "Actual: Purchase"],
            ax=ax_cm,
        )
        ax_cm.set_title(f"Confusion Matrix (Test Set, n = {len(y_test):,})", fontsize=12, fontweight="bold", pad=12)
        ax_cm.set_xlabel("Predicted Label", fontsize=10.5)
        ax_cm.set_ylabel("True Label", fontsize=10.5)
        fig_cm.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    with exp_col:
        st.markdown("**Understanding Every Metric in Plain English:**")
        st.markdown(
            f"""
            * **Accuracy ({metrics['accuracy']*100:.2f}%):** Overall share of test sessions predicted correctly
              (`{tn + tp:,}` of `{len(y_test):,}`).
            * **Error Rate ({metrics['error_rate']*100:.2f}%):** Share of misclassified test sessions
              (`1 - Accuracy`, `{fp + fn:,}` errors: `{fp}` false alarms + `{fn}` missed purchases).
            * **Precision ({metrics['precision']*100:.2f}%):** When the model predicts **Purchase Likely**, it is
              correct `{tp}` out of `{tp + fp}` times—useful for avoiding wasted promotional discounts on non-buyers.
            * **Recall ({metrics['recall']*100:.2f}%):** Out of all `{tp + fn}` actual buyers in the test set, the
              model successfully catches `{tp}` (`{metrics['recall']*100:.2f}%`), missing `{fn}` buyers.
            * **F1-Score ({metrics['f1']*100:.2f}%):** Harmonic mean of Precision and Recall, balancing missed sales
              against false positives on the minority purchase class.
            """
        )

    # Critical Imbalance Critique
    st.markdown(
        f"""
        <div class="warning-card">
            <strong>Critical Evaluation — Why Accuracy Alone Is Not Enough:</strong><br/>
            Because <strong>{metrics['majority_baseline']*100:.2f}%</strong> of sessions are <code>Revenue = False</code>,
            a dummy classifier always predicting "No Purchase" would score <strong>{metrics['majority_baseline']*100:.2f}%</strong>
            accuracy with 0% recall. Our kNN model beats that baseline (<strong>{metrics['accuracy']*100:.2f}%</strong> accuracy,
            <strong>{metrics['precision']*100:.2f}%</strong> precision), but its moderate <strong>Recall ({metrics['recall']*100:.2f}%)</strong>
            reveals a key limitation of unweighted kNN on imbalanced, 75-dimensional encoded data: minority-class buyers are often
            outnumbered in local Euclidean neighborhoods. Future improvements could explore class-weighted models,
            decision-threshold tuning on validation folds, or tree ensembles such as Random Forest / Gradient Boosting.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Training-set-only k comparison (NO test set tuning!)
    st.markdown('<div class="section-header">3. Comparing Neighbor Counts (`k`) via Training-Set 5-Fold Cross-Validation</div>', unsafe_allow_html=True)
    st.caption(
        "Important: To prevent test-set leakage, all candidate k values below are evaluated strictly using "
        "5-fold Stratified Cross-Validation on the 9,864-row training set only—never on the test set."
    )
    k_cv_df = artifacts["k_cv_df"]
    kv_c1, kv_c2 = st.columns([1.3, 1.0], gap="large")
    with kv_c1:
        fig_k, ax_k = plt.subplots(figsize=(6.8, 3.6))
        ax_k.plot(
            k_cv_df["k (Neighbors)"],
            k_cv_df["5-Fold CV Accuracy"],
            marker="o",
            linewidth=2.2,
            color=PALETTE["primary"],
            label="5-Fold CV Accuracy",
        )
        ax_k.plot(
            k_cv_df["k (Neighbors)"],
            k_cv_df["5-Fold CV F1-Score"],
            marker="s",
            linewidth=2.2,
            color=PALETTE["purchase"],
            label="5-Fold CV F1-Score (Purchase)",
        )
        ax_k.axvline(DEFAULT_K, color=PALETTE["warning"], linestyle="--", alpha=0.8, label=f"Selected Model (k={DEFAULT_K})")
        ax_k.set_title("Effect of k on Training-Set Cross-Validation Performance", fontsize=11.5, fontweight="bold", pad=10)
        ax_k.set_xlabel("Number of Neighbors (k)", fontsize=10)
        ax_k.set_ylabel("Cross-Validation Score", fontsize=10)
        ax_k.set_xticks(k_cv_df["k (Neighbors)"])
        ax_k.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0")
        _style_axis(ax_k, grid_axis="y")
        fig_k.tight_layout()
        st.pyplot(fig_k)
        plt.close(fig_k)

    with kv_c2:
        st.dataframe(k_cv_df, width="stretch", hide_index=True)
        st.caption(
            "Larger k values slightly smooth CV Accuracy toward the majority class while lowering F1-Score on buyers; "
            f"`k = {DEFAULT_K}` offers a balanced trade-off between accuracy and positive-class F1."
        )


# ---------------------------------------------------------------------------
# TAB 6 — MAKE A PREDICTION
# ---------------------------------------------------------------------------
def render_tab_prediction(df: pd.DataFrame, artifacts: Dict[str, Any]) -> None:
    """Render Tab 6: Live Interactive Purchase Intention Prediction Form (All 17 Predictors)."""
    metrics = artifacts["metrics"]
    knn_pipeline = artifacts["knn_pipeline"]

    st.markdown(
        """
        Enter values for all **17 session predictors** below and click **Predict Purchase Intention**.
        Your input is converted into a DataFrame matching the exact training schema and transformed through
        the **exact same fitted preprocessing pipeline** (`StandardScaler` + `OneHotEncoder`)—no new model
        is trained on submission.
        """
    )

    # Always-visible reliability banner next to / above prediction area
    rel_c1, rel_c2, rel_c3, rel_c4 = st.columns(4)
    rel_c1.metric("Active Classifier", f"kNN (k={DEFAULT_K})")
    rel_c2.metric("Model Test Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    rel_c3.metric("Model Error Rate", f"{metrics['error_rate'] * 100:.2f}%")
    rel_c4.metric("Purchase F1-Score", f"{metrics['f1'] * 100:.2f}%")

    # Prepare sorted valid options from actual dataset
    os_options = sorted(df["OperatingSystems"].unique().tolist())
    browser_options = sorted(df["Browser"].unique().tolist())
    region_options = sorted(df["Region"].unique().tolist())
    traffic_options = sorted(df["TrafficType"].unique().tolist())
    visitor_options = ["Returning_Visitor", "New_Visitor", "Other"]
    special_day_options = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    with st.form("prediction_form"):
        # Section 1: Browsing Behavior
        st.markdown('<div class="section-header">Section 1 — Browsing Behavior</div>', unsafe_allow_html=True)
        b1, b2, b3 = st.columns(3)
        with b1:
            page_values = st.number_input(
                "PageValues (0.0 – 362.0)",
                min_value=0.0,
                max_value=float(np.ceil(df["PageValues"].max())),
                value=35.0,
                step=1.0,
                help="Average Google Analytics value for pages visited before a transaction. Dataset median: 0.0 (Buyers mean: 27.27).",
            )
        with b2:
            bounce_rates = st.slider(
                "BounceRates (0.00 – 0.20)",
                min_value=0.0,
                max_value=0.20,
                value=0.000,
                step=0.001,
                format="%.3f",
                help="Share of visitors who enter and immediately leave from these pages. Buyers median: 0.000.",
            )
        with b3:
            exit_rates = st.slider(
                "ExitRates (0.00 – 0.20)",
                min_value=0.0,
                max_value=0.20,
                value=0.010,
                step=0.001,
                format="%.3f",
                help="Share of pageviews that were the last page in the session. Buyers median: 0.016.",
            )

        # Section 2: Page Activity and Duration
        st.markdown('<div class="section-header">Section 2 — Page Activity and Duration</div>', unsafe_allow_html=True)
        p1, p2, p3 = st.columns(3)
        with p1:
            administrative = st.number_input(
                "Administrative Pages (0 – 27)",
                min_value=0,
                max_value=int(df["Administrative"].max()),
                value=2,
                step=1,
            )
            administrative_duration = st.number_input(
                "Administrative Duration in sec (0 – 3,399)",
                min_value=0.0,
                max_value=float(np.ceil(df["Administrative_Duration"].max())),
                value=50.0,
                step=5.0,
            )
        with p2:
            informational = st.number_input(
                "Informational Pages (0 – 24)",
                min_value=0,
                max_value=int(df["Informational"].max()),
                value=0,
                step=1,
            )
            informational_duration = st.number_input(
                "Informational Duration in sec (0 – 2,550)",
                min_value=0.0,
                max_value=float(np.ceil(df["Informational_Duration"].max())),
                value=0.0,
                step=5.0,
            )
        with p3:
            product_related = st.number_input(
                "ProductRelated Pages (0 – 705)",
                min_value=0,
                max_value=int(df["ProductRelated"].max()),
                value=25,
                step=1,
            )
            product_related_duration = st.number_input(
                "ProductRelated Duration in sec (0 – 63,974)",
                min_value=0.0,
                max_value=float(np.ceil(df["ProductRelated_Duration"].max())),
                value=950.0,
                step=25.0,
            )

        # Section 3: Visitor Characteristics
        st.markdown('<div class="section-header">Section 3 — Visitor Characteristics</div>', unsafe_allow_html=True)
        v1, v2, v3, v4 = st.columns(4)
        with v1:
            visitor_type = st.selectbox(
                "VisitorType",
                options=visitor_options,
                index=0,
            )
        with v2:
            month = st.selectbox(
                "Month",
                options=MONTH_ORDER,
                index=MONTH_ORDER.index("Nov"),
            )
        with v3:
            weekend_label = st.selectbox(
                "Weekend Session?",
                options=["False (Weekday)", "True (Weekend)"],
                index=0,
            )
        with v4:
            special_day = st.select_slider(
                "SpecialDay Closeness",
                options=special_day_options,
                value=0.0,
                help="0.0 = regular day; 1.0 = peak closeness to a major shopping holiday.",
            )

        # Section 4: Technical and Session Information
        st.markdown('<div class="section-header">Section 4 — Technical and Session Information</div>', unsafe_allow_html=True)
        t1, t2, t3, t4 = st.columns(4)
        with t1:
            operating_systems = st.selectbox(
                "OperatingSystems (Code 1–8)",
                options=os_options,
                index=os_options.index(2),
            )
        with t2:
            browser = st.selectbox(
                "Browser (Code 1–13)",
                options=browser_options,
                index=browser_options.index(2),
            )
        with t3:
            region = st.selectbox(
                "Region (Code 1–9)",
                options=region_options,
                index=region_options.index(1),
            )
        with t4:
            traffic_type = st.selectbox(
                "TrafficType (Code 1–20)",
                options=traffic_options,
                index=traffic_options.index(2),
            )

        st.markdown("")
        submitted = st.form_submit_button(
            "Predict Purchase Intention",
            type="primary",
            width="stretch",
        )

    if submitted:
        weekend_bool = weekend_label.startswith("True")
        input_record = {
            "Administrative": int(administrative),
            "Administrative_Duration": float(administrative_duration),
            "Informational": int(informational),
            "Informational_Duration": float(informational_duration),
            "ProductRelated": int(product_related),
            "ProductRelated_Duration": float(product_related_duration),
            "BounceRates": float(bounce_rates),
            "ExitRates": float(exit_rates),
            "PageValues": float(page_values),
            "SpecialDay": float(special_day),
            "Month": str(month),
            "OperatingSystems": str(operating_systems),
            "Browser": str(browser),
            "Region": str(region),
            "TrafficType": str(traffic_type),
            "VisitorType": str(visitor_type),
            "Weekend": str(weekend_bool),
        }

        # Exact column ordering and dtypes matching X_train
        input_df = pd.DataFrame([input_record])[ALL_FEATURES]
        for col in CATEGORICAL_FEATURES:
            input_df[col] = input_df[col].astype(str)

        pred_class = bool(knn_pipeline.predict(input_df)[0])
        proba = knn_pipeline.predict_proba(input_df)[0]
        classes = list(knn_pipeline.classes_)
        prob_true = float(proba[classes.index(True)])
        prob_false = float(proba[classes.index(False)])

        st.markdown('<div class="section-header">Prediction Result</div>', unsafe_allow_html=True)
        res_left, res_right = st.columns([1.45, 1.0], gap="large")

        with res_left:
            if pred_class:
                st.markdown(
                    f"""
                    <div class="pred-likely">
                        <div class="pred-title" style="color: {PALETTE['purchase']};">✓ Purchase Likely (Revenue = True)</div>
                        <p class="pred-sub">
                            Based on the {DEFAULT_K} closest historical shopping sessions in the training data,
                            this visitor exhibits high purchase intention (estimated purchase probability: <strong>{prob_true*100:.1f}%</strong>).
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="pred-unlikely">
                        <div class="pred-title" style="color: {PALETTE['text']};">✕ Purchase Unlikely (Revenue = False)</div>
                        <p class="pred-sub">
                            Based on the {DEFAULT_K} closest historical shopping sessions in the training data,
                            this session is unlikely to end in a purchase (estimated no-purchase probability: <strong>{prob_false*100:.1f}%</strong>).
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            p_col1, p_col2, p_col3, p_col4 = st.columns(4)
            p_col1.metric("Purchase Probability", f"{prob_true * 100:.1f}%")
            p_col2.metric("No-Purchase Probability", f"{prob_false * 100:.1f}%")
            p_col3.metric("Model Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
            p_col4.metric("Model Error Rate", f"{metrics['error_rate'] * 100:.2f}%")

        with res_right:
            fig_p, ax_p = plt.subplots(figsize=(5.2, 2.8))
            bar_labels = ["No Purchase\n(False)", "Purchase\n(True)"]
            bar_vals = [prob_false * 100.0, prob_true * 100.0]
            bar_colors = [PALETTE["no_purchase"], PALETTE["purchase"]]
            bars = ax_p.barh(bar_labels, bar_vals, color=bar_colors, height=0.52)
            ax_p.set_xlim(0, 115)
            ax_p.set_xlabel("Estimated Probability (%)")
            ax_p.set_title("Class Probability Estimate", fontsize=11, fontweight="bold", pad=8)
            _style_axis(ax_p, grid_axis="x")
            for bar, v in zip(bars, bar_vals):
                ax_p.text(
                    v + 2.0,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{v:.1f}%",
                    va="center",
                    fontweight="bold",
                    fontsize=10,
                    color=PALETTE["text"],
                )
            fig_p.tight_layout()
            st.pyplot(fig_p)
            plt.close(fig_p)

        with st.expander("View submitted 17-feature input record sent to the fitted Pipeline"):
            st.dataframe(input_df, width="stretch", hide_index=True)

        st.info(
            "**Disclaimer:** Predictions are probabilistic estimates derived from historical e-commerce session "
            f"patterns using a kNN classifier (test accuracy: {metrics['accuracy']*100:.2f}%, error rate: "
            f"{metrics['error_rate']*100:.2f}%). They support decision-making and are not guarantees of individual customer behavior."
        )
