🚀 **Live Interactive Demo:** [Launch Telco Churn Retention App](https://streamlit.app)
# 📡 Telco Customer Churn Prediction & Expected-Value Retention Engine

An end-to-end machine learning and decision-optimization pipeline that predicts telecom customer churn, calibrates risk probabilities, and ranks retention interventions by **Expected Net Savings** (`P(churn) × 12-Month CLV × Save Rate − Offer Cost`).

📄 **Executive Summary:** See [`reports/business_memo.md`](reports/business_memo.md) for the 1-page retention targeting strategy and segment ROI breakdown.

---

## 1. Business Brief & Problem Framing
* **Objective:** Identify high-risk subscribers early and allocate limited retention budgets to maximize net retained revenue rather than raw classification accuracy.
* **Primary Ranking Metric:** **Precision@10%** and **PR-AUC** (aligned with monthly retention outreach capacity under a ~26.5% baseline churn rate).
* **Leakage Prevention:** Removed post-hoc cumulative `TotalCharges` (`0.999` correlation with `tenure × MonthlyCharges` and missing on `tenure == 0` accounts) and fitted all encoders, scalers, and probability calibrators strictly inside training/validation splits.

---

## 2. System Architecture

```text
Raw Telco CSV (7,043 rows)
       │
       ▼
[ src/data.py ] ──► Stratified 70% Train / 15% Val / 15% Test Split
       │
       ▼
[ src/features.py ] ──► tenure_bucket, total_services, charges_per_service + ColumnTransformer
       │
       ▼
[ src/train.py ] ──► Dummy Baseline | Logistic Regression | LightGBM + Sigmoid Calibration
       │
       ▼
[ src/evaluate.py ] ──► ROC-AUC, PR-AUC, Precision@k, Brier Score + Expected Savings Policy
       │
       ├──► [ src/predict.py ] (CLI Customer Scorer)
       └──► [ app.py ] (Interactive Streamlit Retention Demo)
```

---

## 3. Model Comparison Results (Held-Out Test Set, N = 1,057)

| Model | ROC-AUC | PR-AUC | Brier Score | Precision@5% | Precision@10% | Precision@20% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Class (Dummy) | 0.5000 | 0.2658 | 0.7342 | 0.2642 | 0.2642 | 0.2642 |
| Logistic Regression (`balanced`) | **0.8453** | **0.6714** | 0.1619 | 0.8113 | **0.7925** | **0.7123** |
| LightGBM (`balanced`) | 0.8342 | 0.6598 | 0.1604 | **0.9057** | 0.7736 | 0.7075 |
| LightGBM (Sigmoid Calibrated) | 0.8342 | 0.6598 | **0.1361** | **0.9057** | 0.7736 | 0.7075 |

---

## 4. Key Insights & Business Impact
1. **Contract & Tenure Dominate Risk:** SHAP analysis shows month-to-month contracts and the first 6 months of tenure are the strongest drivers of churn, followed by Fiber optic internet, electronic check payments, and lack of Online Security / Tech Support.
2. **Probability Calibration Matters for ROI:** Applying sigmoid calibration on the validation set improves the Brier score from `0.1604` to `0.1361`, preventing inflated probability estimates from overstating expected retention dollars.
3. **6.77× Net Revenue Lift:** Targeting the **top 10% (106 customers)** ranked by Expected Net Savings yields **$20,967.85** in expected net retained revenue vs. **$3,098.35** for random 10% outreach (**+$17,869.50 incremental gain**).

---

## 5. How to Run

```bash
# 1. Activate virtual environment and install dependencies
pip install -r requirements.txt

# 2. Train models, calibrate probabilities, and save artifact
python -m src.train

# 3. Score a customer via the CLI
python -m src.predict --tenure 3 --monthly-charges 95 --contract "Month-to-month"

# 4. Launch the interactive Streamlit demo app
streamlit run app.py
```
