from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_SEED = 42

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


def load_raw_data(csv_path: str | Path) -> pd.DataFrame:
    """Load raw Telco CSV and clean basic formatting issues."""
    df = pd.read_csv(csv_path)
    # Drop identifier and post-hoc cumulative TotalCharges (0.999 corr with tenure * MonthlyCharges)
    df = df.drop(columns=["customerID", "TotalCharges"], errors="ignore")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-driven derived features prior to splitting."""
    data = df.copy()

    # 1. Tenure buckets (captures early-tenure churn cliff)
    data["tenure_bucket"] = pd.cut(
        data["tenure"],
        bins=[-1, 6, 12, 24, 48, np.inf],
        labels=["0-6m", "6-12m", "12-24m", "24-48m", "48m+"],
    ).astype(str)

    # 2. Total active services & charges per service
    active_services = (data[SERVICE_COLS] == "Yes").sum(axis=1)
    data["total_services"] = active_services
    data["charges_per_service"] = data["MonthlyCharges"] / (active_services + 1)

    return data


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build leak-free preprocessing pipeline for numeric and categorical columns."""
    cat_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ]
    )
    return preprocessor


def prepare_datasets(
    csv_path: str | Path = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv",
    seed: int = RANDOM_SEED,
) -> dict:
    """
    End-to-end pipeline: raw CSV -> engineered features -> stratified 70/15/15 splits
    -> fitted preprocessor -> model-ready numpy arrays + feature names.
    """
    df = load_raw_data(csv_path)
    df = engineer_features(df)

    y = (df["Churn"] == "Yes").astype(int).to_numpy()
    X = df.drop(columns=["Churn"])

    # Stratified split: 70% train, 30% temp (no timestamps available for time-aware split)
    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed
    )
    # Split 30% temp evenly into 15% validation and 15% test
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp_raw, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )

    preprocessor = build_preprocessor(X_train_raw)
    X_train = preprocessor.fit_transform(X_train_raw)
    X_val = preprocessor.transform(X_val_raw)
    X_test = preprocessor.transform(X_test_raw)

    feature_names = preprocessor.get_feature_names_out().tolist()

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "feature_names": feature_names,
        "preprocessor": preprocessor,
        "raw_splits": (X_train_raw, X_val_raw, X_test_raw),
    }


if __name__ == "__main__":
    splits = prepare_datasets()
    print(f"Train shape: {splits['X_train'].shape} | Churn rate: {splits['y_train'].mean():.3f}")
    print(f"Val shape:   {splits['X_val'].shape} | Churn rate: {splits['y_val'].mean():.3f}")
    print(f"Test shape:  {splits['X_test'].shape} | Churn rate: {splits['y_test'].mean():.3f}")
    print(f"Total model-ready features: {len(splits['feature_names'])}")