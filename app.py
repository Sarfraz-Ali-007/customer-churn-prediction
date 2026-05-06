import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------
# Load model + encoders
# -----------------------------
model = joblib.load("models/churn_model.pkl")
encoders = joblib.load("models/encoders.pkl")

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Customer Churn AI Dashboard",
    page_icon="📊",
    layout="centered"
)

st.title("📊 Customer Churn Prediction Dashboard")
st.markdown("### business analytics for customer retention")

st.divider()

# -----------------------------
# Input Form
# -----------------------------
st.subheader("📥 Customer Information Input")

col1, col2 = st.columns(2)

with col1:
    tenure = st.number_input("Tenure (months)", 1, 72, 12)
    monthly_charges = st.number_input("Monthly Charges", 10, 200, 70)
    total_charges = st.number_input("Total Charges", 10, 10000, 1000)
    senior = st.selectbox("Senior Citizen", [0, 1])

with col2:
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
    gender = st.selectbox("Gender", ["Male", "Female"])

st.divider()

# -----------------------------
# Encode function using saved encoders
# -----------------------------
def encode(col, value):
    return encoders[col].transform([value])[0]

# -----------------------------
# Prediction Button
# -----------------------------
if st.button("🚀 Predict Churn Risk"):

    # Prepare input
    input_data = pd.DataFrame([{
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Contract": encode("Contract", contract),
        "InternetService": encode("InternetService", internet),
        "PaymentMethod": encode("PaymentMethod", payment),
        "gender": encode("gender", gender),
        "SeniorCitizen": senior
    }])

    # Prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    # Risk level
    if probability < 0.3:
        risk = "🟢 Low Risk"
        color = "green"
    elif probability < 0.7:
        risk = "🟡 Medium Risk"
        color = "orange"
    else:
        risk = "🔴 High Risk"
        color = "red"

    # -----------------------------
    # Output Dashboard
    # -----------------------------
    st.subheader("📊 Prediction Result")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Churn Probability", f"{probability:.2%}")

    with col2:
        st.metric("Prediction", "Will Churn" if prediction == 1 else "Will Stay")

    with col3:
        st.metric("Risk Level", risk)

    st.divider()

    # -----------------------------
    # Business Insight Section
    # -----------------------------
    st.subheader("💡 Business Insight")

    if prediction == 1:
        st.error("⚠️ This customer is likely to leave. Recommend retention offer.")
        st.write("- Offer discount or loyalty plan")
        st.write("- Improve customer engagement")
        st.write("- Check service satisfaction")
    else:
        st.success("✅ This customer is stable. Focus on upselling opportunities.")
        st.write("- Offer premium plans")
        st.write("- Cross-sell services")