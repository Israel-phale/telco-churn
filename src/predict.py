import argparse
from pathlib import Path
import joblib
import pandas as pd

from src.evaluate import recommend_action
from src.features import engineer_features
from src.train import run_training_pipeline


def score_customer(
    customer_dict: dict,
    artifact_path: str | Path = "models/churn_pipeline.joblib",
) -> dict:
    """Score a single customer dictionary and return calibrated risk + recommended action."""
    if not Path(artifact_path).exists():
        run_training_pipeline(artifact_path=artifact_path)

    bundle = joblib.load(artifact_path)
    df_single = pd.DataFrame([customer_dict])
    df_feat = engineer_features(df_single)
    X_proc = bundle["preprocessor"].transform(df_feat)

    p_churn = float(bundle["model"].predict_proba(X_proc)[0, 1])
    return recommend_action(
        p_churn=p_churn,
        monthly_charges=float(customer_dict["MonthlyCharges"]),
        median_charge=bundle["median_charge"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a Telco customer for churn risk.")
    parser.add_argument("--tenure", type=int, default=3, help="Months with company")
    parser.add_argument("--monthly-charges", type=float, default=89.50, help="Monthly bill ($)")
    parser.add_argument("--contract", type=str, default="Month-to-month", help="Contract type")
    parser.add_argument("--internet", type=str, default="Fiber optic", help="Internet service")
    parser.add_argument("--payment", type=str, default="Electronic check", help="Payment method")
    parser.add_argument("--tech-support", type=str, default="No", help="TechSupport (Yes/No)")
    parser.add_argument("--online-security", type=str, default="No", help="OnlineSecurity (Yes/No)")
    args = parser.parse_args()

    sample_customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": args.tenure,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": args.internet,
        "OnlineSecurity": args.online_security,
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": args.tech_support,
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": args.contract,
        "PaperlessBilling": "Yes",
        "PaymentMethod": args.payment,
        "MonthlyCharges": args.monthly_charges,
    }

    result = score_customer(sample_customer)
    print("=== CUSTOMER CHURN & RETENTION ACTION ===")
    for k, v in result.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()