import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def precision_at_k(y_true: np.ndarray, y_prob: np.ndarray, k_pct: float) -> float:
    """Precision within the top k% highest-risk predicted customers."""
    n_top = max(1, int(np.ceil(len(y_true) * k_pct)))
    top_idx = np.argsort(y_prob)[::-1][:n_top]
    return float(np.mean(y_true[top_idx]))


def evaluate_predictions(name: str, y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Compute ROC-AUC, PR-AUC, Brier score, and Precision@5%, 10%, 20%."""
    return {
        "Model": name,
        "ROC-AUC": round(roc_auc_score(y_true, y_prob), 4),
        "PR-AUC": round(average_precision_score(y_true, y_prob), 4),
        "Brier Score": round(brier_score_loss(y_true, y_prob), 4),
        "Precision@5%": round(precision_at_k(y_true, y_prob, 0.05), 4),
        "Precision@10%": round(precision_at_k(y_true, y_prob, 0.10), 4),
        "Precision@20%": round(precision_at_k(y_true, y_prob, 0.20), 4),
    }


def recommend_action(p_churn: float, monthly_charges: float, median_charge: float = 70.35) -> dict:
    """Assign segment, intervention, save rate, offer cost, and expected net savings."""
    clv_12m = monthly_charges * 12.0
    if p_churn >= 0.45 and monthly_charges >= median_charge:
        segment = "High-Value / High-Risk"
        action = "Personal Retention Call + Loyalty Credit"
        save_rate, offer_cost = 0.35, 60.0
    elif p_churn >= 0.45 and monthly_charges < median_charge:
        segment = "Low-Value / High-Risk"
        action = "Automated Email Discount Offer"
        save_rate, offer_cost = 0.20, 15.0
    elif 0.25 <= p_churn < 0.45 and monthly_charges >= median_charge:
        segment = "High-Value / Medium-Risk"
        action = "Proactive Account Check-In Email"
        save_rate, offer_cost = 0.15, 5.0
    else:
        segment = "Low-Risk / Monitor"
        action = "Do Not Disturb (No Offer)"
        save_rate, offer_cost = 0.0, 0.0

    expected_net_savings = p_churn * clv_12m * save_rate - offer_cost
    return {
        "p_churn": round(float(p_churn), 4),
        "clv_12m": round(float(clv_12m), 2),
        "segment": segment,
        "recommended_action": action,
        "offer_cost": offer_cost,
        "expected_net_savings": round(float(expected_net_savings), 2),
    }