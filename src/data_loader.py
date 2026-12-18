"""Data loading, schema definitions, and feature metadata for the UCI Online Shoppers dataset."""

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import streamlit as st

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "online_shoppers_intention.csv"

TARGET_COL = "Revenue"

NUMERIC_FEATURES: List[str] = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]

CATEGORICAL_FEATURES: List[str] = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

ALL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

MONTH_ORDER: List[str] = [
    "Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
]

FEATURE_METADATA: Dict[str, Dict[str, str]] = {
    "Administrative": {
        "group": "Page Activity & Duration",
        "modeling_type": "Numeric (Integer)",
        "description": "Number of account management or administrative pages visited in the session.",
    },
    "Administrative_Duration": {
        "group": "Page Activity & Duration",
        "modeling_type": "Numeric (Continuous)",
        "description": "Total time (in seconds) spent on administrative pages during the session.",
    },
    "Informational": {
        "group": "Page Activity & Duration",
        "modeling_type": "Numeric (Integer)",
        "description": "Number of informational pages (e.g., site policies, contact, FAQ) visited.",
    },
    "Informational_Duration": {
        "group": "Page Activity & Duration",
        "modeling_type": "Numeric (Continuous)",
        "description": "Total time (in seconds) spent on informational pages during the session.",
    },
    "ProductRelated": {
        "group": "Page Activity & Duration",
        "modeling_type": "Numeric (Integer)",
        "description": "Number of product-related pages viewed by the visitor.",
    },
    "ProductRelated_Duration": {
        "group": "Page Activity & Duration",
        "modeling_type": "Numeric (Continuous)",
        "description": "Total time (in seconds) spent browsing product-related pages.",
    },
    "BounceRates": {
        "group": "Browsing Behavior",
        "modeling_type": "Numeric (Continuous)",
        "description": "Average Google Analytics bounce rate of pages visited (share of single-page exits).",
    },
    "ExitRates": {
        "group": "Browsing Behavior",
        "modeling_type": "Numeric (Continuous)",
        "description": "Average Google Analytics exit rate of pages visited (share of pageviews ending a session).",
    },
    "PageValues": {
        "group": "Browsing Behavior",
        "modeling_type": "Numeric (Continuous)",
        "description": "Average Google Analytics value for pages visited before completing an e-commerce transaction.",
    },
    "SpecialDay": {
        "group": "Visitor Characteristics",
        "modeling_type": "Numeric (Discrete 0.0–1.0)",
        "description": "Closeness of the visit date to a special shopping day (e.g., Valentine's Day, Mother's Day).",
    },
    "Month": {
        "group": "Visitor Characteristics",
        "modeling_type": "Categorical (Nominal)",
        "description": "Calendar month of the shopping session (10 months present in the dataset).",
    },
    "OperatingSystems": {
        "group": "Technical & Session Info",
        "modeling_type": "Categorical (Nominal Code 1–8)",
        "description": "Anonymized numeric code representing the visitor's operating system.",
    },
    "Browser": {
        "group": "Technical & Session Info",
        "modeling_type": "Categorical (Nominal Code 1–13)",
        "description": "Anonymized numeric code representing the visitor's web browser.",
    },
    "Region": {
        "group": "Technical & Session Info",
        "modeling_type": "Categorical (Nominal Code 1–9)",
        "description": "Anonymized numeric code for the visitor's geographic region.",
    },
    "TrafficType": {
        "group": "Technical & Session Info",
        "modeling_type": "Categorical (Nominal Code 1–20)",
        "description": "Anonymized numeric code for the traffic source (e.g., banner, SMS, direct, search).",
    },
    "VisitorType": {
        "group": "Visitor Characteristics",
        "modeling_type": "Categorical (Nominal)",
        "description": "Visitor category: Returning_Visitor, New_Visitor, or Other.",
    },
    "Weekend": {
        "group": "Visitor Characteristics",
        "modeling_type": "Categorical (Boolean)",
        "description": "Boolean indicator showing whether the session occurred on a weekend.",
    },
    "Revenue": {
        "group": "Target Variable",
        "modeling_type": "Binary Target (Boolean)",
        "description": "Whether the session ended with a completed purchase (True) or not (False).",
    },
}


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    """Load the official UCI Online Shoppers Purchasing Intention dataset."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Ensure data/online_shoppers_intention.csv exists."
        )
    return pd.read_csv(DATA_PATH)


def prepare_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate X (17 predictors) and y (Revenue) with consistent dtypes for modeling.

    Nominal code columns (OperatingSystems, Browser, Region, TrafficType) and Weekend
    are cast to strings so OneHotEncoder treats them strictly as categorical levels.
    """
    X = df[ALL_FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype(str)
    y = df[TARGET_COL].astype(bool)
    return X, y


def build_feature_dictionary_df(df: pd.DataFrame) -> pd.DataFrame:
    """Create a clean schema summary DataFrame for Tab 1."""
    rows = []
    for col in df.columns:
        meta = FEATURE_METADATA[col]
        rows.append(
            {
                "Variable": col,
                "Role": "Target" if col == TARGET_COL else "Predictor",
                "Raw Pandas Dtype": str(df[col].dtype),
                "Modeling Type": meta["modeling_type"],
                "Unique Values": int(df[col].nunique()),
                "Description": meta["description"],
            }
        )
    return pd.DataFrame(rows)
