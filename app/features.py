"""Step 2 & 3 — Retrieve features from the database and preprocess them."""
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.db import get_engine

# The SQL query the model uses: a 3-table join exposed as a view.
FEATURE_QUERY = """
SELECT customer_id, gender, senior_citizen, partner, dependents, tenure_months,
       phone_service, multiple_lines, internet_service, online_security, online_backup,
       device_protection, tech_support, streaming_tv, streaming_movies,
       contract_type, paperless_billing, payment_method, monthly_charges, total_charges,
       churned
FROM v_customer_features
"""

NUMERIC = ["tenure_months", "monthly_charges", "total_charges", "avg_monthly_spend"]
BOOLEAN = ["senior_citizen", "partner", "dependents", "phone_service", "paperless_billing"]
CATEGORICAL = [
    "gender", "multiple_lines", "internet_service", "online_security", "online_backup",
    "device_protection", "tech_support", "streaming_tv", "streaming_movies",
    "contract_type", "payment_method",
]
FEATURES = NUMERIC + BOOLEAN + CATEGORICAL


def fetch_features(where: str = "", params: dict | None = None) -> tuple[pd.DataFrame, float]:
    """Pull rows straight from PostgreSQL into a DataFrame. Returns (df, seconds)."""
    t0 = time.perf_counter()
    with get_engine().connect() as conn:
        sql = FEATURE_QUERY + (" " + where if where else "") + " ORDER BY customer_id"  # deterministic order
        df = pd.read_sql_query(sql, conn, params=params)
    return df, time.perf_counter() - t0


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Data cleaning + feature engineering (done in pandas, before the sklearn pipeline)."""
    df = df.copy()
    df["monthly_charges"] = pd.to_numeric(df["monthly_charges"], errors="coerce")
    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
    # Customers with tenure 0 have not been billed yet -> total charges is really 0
    df.loc[df["total_charges"].isna() & (df["tenure_months"] == 0), "total_charges"] = 0.0
    # Engineered feature: average spend per month of tenure
    df["avg_monthly_spend"] = np.where(
        df["tenure_months"] > 0, df["total_charges"] / df["tenure_months"].clip(lower=1), df["monthly_charges"]
    )
    for col in BOOLEAN:
        df[col] = df[col].astype(int)
    df = df.drop_duplicates(subset="customer_id")
    return df


def build_preprocessor() -> ColumnTransformer:
    """Normalization (z-score) for numerics, one-hot encoding for categoricals."""
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("bool", "passthrough", BOOLEAN),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
