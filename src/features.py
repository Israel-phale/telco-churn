import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-driven features: tenure_bucket, total_services, charges_per_service."""
    data = df.copy()
    data["tenure_bucket"] = pd.cut(
        data["tenure"],
        bins=[-1, 6, 12, 24, 48, np.inf],
        labels=["0-6m", "6-12m", "12-24m", "24-48m", "48m+"],
    ).astype(str)

    active_services = (data[SERVICE_COLS] == "Yes").sum(axis=1)
    data["total_services"] = active_services
    data["charges_per_service"] = data["MonthlyCharges"] / (active_services + 1)
    return data


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build leak-free ColumnTransformer for numeric scaling and one-hot encoding."""
    cat_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ]
    )