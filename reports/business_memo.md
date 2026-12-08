# Retention Targeting Strategy & Expected-Value Business Memo

**To:** VP of Customer Retention & Lifecycle Marketing  
**From:** Data Science & Analytics  
**Subject:** Expected-Savings Customer Churn Targeting Recommendation  

---

## Executive Recommendation
Instead of broad, untargeted retention campaigns, we recommend **prioritizing retention outreach strictly by Expected Net Savings** (`P(churn) × 12-Month CLV × Save Rate − Offer Cost`) using calibrated LightGBM churn probabilities.  

On our held-out test cohort (**N = 1,057 customers**), targeting the **top 10% (106 customers)** ranked by Expected Net Savings yields **$20,967.85 in expected net retained revenue**, compared to **$3,098.35** from targeting a random 10% sample—a **6.77× return improvement (+$17,869.50 incremental net gain)** while avoiding unnecessary discounts to low-risk subscribers.

---

## Customer Segmentation & Action Plan (Test Set, N = 1,057)

Customers are segmented into four actionable tiers based on calibrated churn probability (`P(churn)`) and 12-month Customer Lifetime Value (`CLV = MonthlyCharges × 12`, split at the median monthly charge):

| Customer Segment | Action Policy | Customers | Avg. `P(churn)` | Avg. 12m CLV | Total Offer Cost | Expected Net Savings |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1. High-Value / High-Risk** | Personal Retention Call + Loyalty Credit (`35%` save rate, `$60` cost) | 188 | 62.5% | $1,020.10 | $11,280.00 | **$30,623.01** |
| **2. Low-Value / High-Risk** | Automated Email Discount Offer (`20%` save rate, `$15` cost) | 46 | 56.1% | $529.92 | $690.00 | **$2,078.66** |
| **3. High-Value / Med-Risk** | Proactive Account Check-In Email (`15%` save rate, `$5` cost) | 111 | 33.5% | $1,104.99 | $555.00 | **$5,613.48** |
| **4. Low-Risk / Monitor** | Do Not Disturb (`0%` intervention, `$0` cost) | 712 | 11.2% | $650.65 | $0.00 | **$0.00** |
| **Total (Actionable Tiers 1–3)** | **345 Targeted Customers (32.6% of base)** | **345** | — | — | **$12,525.00** | **$38,315.15** |

---

## Key Operational Takeaways
1. **Focus High-Touch Calls on Segment 1 First:** Segment 1 (`188` customers) accounts for **~80% ($30,623.01)** of total expected net savings. If call-center capacity is capped at 10% of the customer base (~106 calls/month), sorting Segment 1 by Expected Net Savings captures **$20,967.85** immediately.
2. **Match Offer Cost to Customer Value:** Low-value, high-risk accounts (Segment 2) remain profitable to target (**+$2,078.66 net**) only because they receive low-cost automated emails (`$15`) rather than `$60` live-agent retention credits.
3. **Protect Margins on Low-Risk Subscribers:** Leaving Segment 4 (`712` customers, `67.4%` of the base) untouched preserves retention budget and prevents unnecessary discounting.