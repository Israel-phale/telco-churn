from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42


def load_raw_data(
    csv_path: str | Path = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv",
) -> pd.DataFrame:
    """Load raw Telco CSV and drop identifier and post-hoc TotalCharges column."""
    df = pd.read_csv(csv_path)
    return df.drop(columns=["customerID", "TotalCharges"], errors="ignore")


def split_data(
    df: pd.DataFrame, seed: int = RANDOM_SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Create stratified 70% train / 15% validation / 15% test splits."""
    y = (df["Churn"] == "Yes").astype(int).to_numpy()
    X = df.drop(columns=["Churn"])

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )
    return X_train, X_val, X_test, y_train, y_val, y_test