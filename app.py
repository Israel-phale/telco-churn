import streamlit as st
from src.predict import score_customer

st.set_page_config(page_title="Telco Churn Retention Engine", page_icon="📡", layout="centered")

st.title("📡 Telco Customer Churn & Retention Decision Engine")
st.markdown(
    "Adjust customer profile attributes below to compute **calibrated churn probability**, "
    "**12-month CLV**, **expected net retention savings**, and the **recommended action**."
)

col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=4)
    monthly_charges = st.slider("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=89.50, step=0.5)
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )

with col2:
    senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

customer = {
    "gender": "Female",
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": internet,
    "OnlineSecurity": online_security,
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": "Yes",
    "PaymentMethod": payment,
    "MonthlyCharges": monthly_charges,
}

result = score_customer(customer)

st.divider()
st.subheader("📊 Scoring & Retention Recommendation")

m1, m2, m3 = st.columns(3)
m1.metric("Calibrated Churn Risk", f"{result['p_churn'] * 100:.1f}%")
m2.metric("12-Month CLV", f"${result['clv_12m']:,.2f}")
m3.metric("Expected Net Savings", f"${result['expected_net_savings']:,.2f}")

st.info(f"**Customer Segment:** {result['segment']}")
st.success(f"**Recommended Action:** {result['recommended_action']} (Offer Cost: ${result['offer_cost']:.0f})")