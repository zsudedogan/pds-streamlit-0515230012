"""Leakage-free preprocessing, feature importance, and kNN classification pipeline."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    load_dataset,
    prepare_features_target,
)

TEST_SIZE = 0.2
RANDOM_STATE = 42
DEFAULT_K = 5


def build_preprocessor(
    numeric_cols: List[str], categorical_cols: List[str]
) -> ColumnTransformer:
    """Create a ColumnTransformer with StandardScaler and OneHotEncoder."""
    transformers = []
    if numeric_cols:
        transformers.append(("num", StandardScaler(), numeric_cols))
    if categorical_cols:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            )
        )
    return ColumnTransformer(transformers=transformers)


def _clean_feature_name(raw_name: str) -> str:
    """Convert ColumnTransformer output names (e.g. num__PageValues) to readable labels."""
    if raw_name.startswith("num__"):
        return raw_name.replace("num__", "", 1)
    if raw_name.startswith("cat__"):
        return raw_name.replace("cat__", "", 1)
    return raw_name


def _extract_original_feature(raw_name: str) -> str:
    """Map an encoded feature name back to its original column name."""
    cleaned = _clean_feature_name(raw_name)
    if raw_name.startswith("num__"):
        return cleaned
    for col in CATEGORICAL_FEATURES:
        if cleaned.startswith(f"{col}_"):
            return col
    return cleaned


@st.cache_resource(show_spinner="Training leakage-free ML pipelines...")
def get_trained_artifacts() -> Dict[str, Any]:
    """Train all modeling artifacts once using a single stratified split without leakage.

    Workflow:
      1. Separate X and y.
      2. Stratified 80/20 train-test split (random_state=42).
      3. Fit Random Forest feature importance pipeline on TRAINING DATA ONLY.
      4. Fit main kNN classification pipeline (StandardScaler + OneHotEncoder + kNN)
         on TRAINING DATA ONLY and evaluate on the held-out test set.
      5. Compare k values via 5-fold Stratified CV on TRAINING DATA ONLY.
      6. Compare full-feature kNN vs top-k feature subset kNN (selected on training data).
    """
    df = load_dataset()
    X, y = prepare_features_target(df)

    # Stratified train-test split preserves the 84.5% / 15.5% Revenue ratio
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # 1. Main leakage-free kNN pipeline (fitted on X_train, y_train only)
    knn_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("classifier", KNeighborsClassifier(n_neighbors=DEFAULT_K)),
        ]
    )
    knn_pipeline.fit(X_train, y_train)

    y_pred = knn_pipeline.predict(X_test)
    y_proba = knn_pipeline.predict_proba(X_test)[:, 1]

    accuracy = float(accuracy_score(y_test, y_pred))
    error_rate = float(1.0 - accuracy)
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred)

    # Majority-class baseline on test set (for honest imbalanced-data comparison)
    majority_baseline = float(max(y_test.mean(), 1.0 - y_test.mean()))

    # 2. Training-set-only 5-fold Stratified CV across candidate k values
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    k_candidates = [3, 5, 7, 9, 11, 15]
    k_rows = []
    for k_val in k_candidates:
        cv_pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                ("classifier", KNeighborsClassifier(n_neighbors=k_val)),
            ]
        )
        cv_acc = float(cross_val_score(cv_pipe, X_train, y_train, cv=cv, scoring="accuracy").mean())
        cv_f1 = float(cross_val_score(cv_pipe, X_train, y_train, cv=cv, scoring="f1").mean())
        k_rows.append(
            {
                "k (Neighbors)": k_val,
                "5-Fold CV Accuracy": round(cv_acc, 4),
                "5-Fold CV Error Rate": round(1.0 - cv_acc, 4),
                "5-Fold CV F1-Score": round(cv_f1, 4),
            }
        )
    k_cv_df = pd.DataFrame(k_rows)

    # 3. Random Forest feature importance fitted on TRAINING DATA ONLY
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_pipeline.fit(X_train, y_train)

    raw_feature_names = rf_pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = rf_pipeline.named_steps["classifier"].feature_importances_

    encoded_importance_df = (
        pd.DataFrame(
            {
                "Encoded Feature": [_clean_feature_name(n) for n in raw_feature_names],
                "Original Variable": [_extract_original_feature(n) for n in raw_feature_names],
                "Importance": importances,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    encoded_importance_df["Rank"] = encoded_importance_df.index + 1
    encoded_importance_df["Importance (%)"] = (
        encoded_importance_df["Importance"] * 100.0
    ).round(2)
    encoded_importance_df = encoded_importance_df[
        ["Rank", "Encoded Feature", "Original Variable", "Importance", "Importance (%)"]
    ]

    grouped_importance_df = (
        encoded_importance_df.groupby("Original Variable", as_index=False)["Importance"]
        .sum()
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    grouped_importance_df["Rank"] = grouped_importance_df.index + 1
    grouped_importance_df["Importance (%)"] = (
        grouped_importance_df["Importance"] * 100.0
    ).round(2)
    grouped_importance_df = grouped_importance_df[
        ["Rank", "Original Variable", "Importance", "Importance (%)"]
    ]

    # 4. Leakage-free Top-K feature subset comparison (top 6 original features from training RF)
    top_k_count = 6
    top_original_features = grouped_importance_df["Original Variable"].head(top_k_count).tolist()
    top_num = [c for c in top_original_features if c in NUMERIC_FEATURES]
    top_cat = [c for c in top_original_features if c in CATEGORICAL_FEATURES]

    top_k_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(top_num, top_cat)),
            ("classifier", KNeighborsClassifier(n_neighbors=DEFAULT_K)),
        ]
    )
    top_k_pipeline.fit(X_train[top_original_features], y_train)
    y_pred_topk = top_k_pipeline.predict(X_test[top_original_features])
    topk_acc = float(accuracy_score(y_test, y_pred_topk))
    topk_f1 = float(f1_score(y_test, y_pred_topk, zero_division=0))
    topk_precision = float(precision_score(y_test, y_pred_topk, zero_division=0))
    topk_recall = float(recall_score(y_test, y_pred_topk, zero_division=0))

    feature_comparison_df = pd.DataFrame(
        [
            {
                "Feature Set": "All 17 Predictors (75 Encoded Features)",
                "Test Accuracy": round(accuracy, 4),
                "Test Error Rate": round(error_rate, 4),
                "Precision (Purchase)": round(precision, 4),
                "Recall (Purchase)": round(recall, 4),
                "F1-Score (Purchase)": round(f1, 4),
            },
            {
                "Feature Set": f"Top-{top_k_count} RF Predictors ({', '.join(top_original_features)})",
                "Test Accuracy": round(topk_acc, 4),
                "Test Error Rate": round(1.0 - topk_acc, 4),
                "Precision (Purchase)": round(topk_precision, 4),
                "Recall (Purchase)": round(topk_recall, 4),
                "F1-Score (Purchase)": round(topk_f1, 4),
            },
        ]
    )

    # Extract fitted scaler & OHE samples from training set for Tab 3 before/after demonstrations
    fitted_pre = knn_pipeline.named_steps["preprocessor"]
    X_train_scaled_num = pd.DataFrame(
        fitted_pre.named_transformers_["num"].transform(X_train[NUMERIC_FEATURES]),
        columns=NUMERIC_FEATURES,
        index=X_train.index,
    )
    ohe_feature_names = fitted_pre.named_transformers_["cat"].get_feature_names_out(
        CATEGORICAL_FEATURES
    )
    X_train_ohe_sample = pd.DataFrame(
        fitted_pre.named_transformers_["cat"].transform(X_train[CATEGORICAL_FEATURES].head(6)),
        columns=ohe_feature_names,
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "knn_pipeline": knn_pipeline,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "metrics": {
            "accuracy": accuracy,
            "error_rate": error_rate,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "majority_baseline": majority_baseline,
            "cm": cm,
        },
        "k_cv_df": k_cv_df,
        "encoded_importance_df": encoded_importance_df,
        "grouped_importance_df": grouped_importance_df,
        "top_original_features": top_original_features,
        "feature_comparison_df": feature_comparison_df,
        "X_train_scaled_num": X_train_scaled_num,
        "X_train_ohe_sample": X_train_ohe_sample,
        "total_encoded_features": int(len(raw_feature_names)),
    }
