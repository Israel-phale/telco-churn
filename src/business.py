from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from src.train import train_and_evaluate


def compute_business_table(
    csv_path: str | Path = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv",
) -> dict:
    """
    Calibrate LightGBM probabilities on validation set, compute Expected Savings
    on the test set, segment customers into action tiers, and simulate Top 10% vs Random 10%.
    """
    res = train_and_evaluate(csv_path=csv_path)
    splits = res["splits"]
    lgbm = res["models"]["LightGBM"]

    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]
    _, _, X_test_raw = splits["raw_splits"]

    calibrator = CalibratedClassifierCV(FrozenEstimator(lgbm), method="sigmoid")
    calibrator.fit(X_val, y_val)
    p_churn = calibrator.predict_proba(X_test)[:, 1]

    df_biz = X_test_raw.copy().reset_index(drop=True)
    df_biz["actual_churn"] = y_test
    df_biz["p_churn"] = p_churn
    
    df_biz["clv_12m"] = df_biz["MonthlyCharges"] * 12.0

    median_charge = df_biz["MonthlyCharges"].median()

    conditions = [
        (df_biz["p_churn"] >= 0.45) & (df_biz["MonthlyCharges"] >= median_charge),
        (df_biz["p_churn"] >= 0.45) & (df_biz["MonthlyCharges"] < median_charge),
        (df_biz["p_churn"] >= 0.25) & (df_biz["p_churn"] < 0.45) & (df_biz["MonthlyCharges"] >= median_charge),
    ]
    tiers = [
        "1. High-Value / High-Risk (Call + Loyalty Credit)",
        "2. Low-Value / High-Risk (Automated Email Offer)",
        "3. High-Value / Med-Risk (Proactive Check-In)",
    ]
    save_rates = [0.35, 0.20, 0.15]
    offer_costs = [60.0, 15.0, 5.0]

    df_biz["segment"] = np.select(conditions, tiers, default="4. Low-Risk / Monitor (No Offer)")
    df_biz["save_rate"] = np.select(conditions, save_rates, default=0.0)
    df_biz["offer_cost"] = np.select(conditions, offer_costs, default=0.0)

    df_biz["expected_gross_saved"] = df_biz["p_churn"] * df_biz["clv_12m"] * df_biz["save_rate"]
    df_biz["expected_net_savings"] = df_biz["expected_gross_saved"] - df_biz["offer_cost"]


    segment_summary = (
        df_biz.groupby("segment", as_index=False)
        .agg(
            customers=("p_churn", "count"),
            avg_p_churn=("p_churn", "mean"),
            avg_clv_12m=("clv_12m", "mean"),
            total_offer_cost=("offer_cost", "sum"),
            expected_net_savings=("expected_net_savings", "sum"),
        )
        .sort_values("segment")
    )

    n_top10 = max(1, int(np.ceil(len(df_biz) * 0.10)))
    top10 = df_biz.sort_values("expected_net_savings", ascending=False).head(n_top10)

    rng = np.random.default_rng(42)
    rand_idx = rng.choice(len(df_biz), size=n_top10, replace=False)
    rand10 = df_biz.iloc[rand_idx].copy()
    
    rand_net = (rand10["p_churn"] * rand10["clv_12m"] * 0.20 - 15.0).sum()
    top10_net = top10["expected_net_savings"].sum()

    simulation = {
        "n_targeted": n_top10,
        "top10_expected_net_savings": round(float(top10_net), 2),
        "random10_expected_net_savings": round(float(rand_net), 2),
        "incremental_gain": round(float(top10_net - rand_net), 2),
        "multiplier": round(float(top10_net / max(rand_net, 1e-6)), 2),
    }

    return {
        "customer_table": df_biz,
        "segment_summary": segment_summary,
        "simulation": simulation,
    }


if __name__ == "__main__":
    out = compute_business_table()
    print("=== SEGMENT SUMMARY (TEST SET, N = 1,057) ===")
    print(out["segment_summary"].to_string(index=False))
    print("\n=== TOP 10% VS RANDOM 10% SIMULATION ===")
    for k, v in out["simulation"].items():
        print(f"{k}: {v}")