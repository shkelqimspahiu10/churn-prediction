import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from sklearn.metrics import confusion_matrix
from model import train, load_and_prepare
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Churn Prediction", layout="wide")
st.title("Customer Churn Prediction")

@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    features = joblib.load("features.pkl")
    return model, scaler, features

model, scaler, features = load_model()

# --- Model Performance ---
st.header("Model Performance")
X, y, _ = load_and_prepare("churn_data.csv")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
y_pred = model.predict(X_test)

acc = (y_pred == y_test).mean()
st.metric("Random Forest Accuracy", f"{acc*100:.1f}%")

cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(cm,
    index=["Actual: No Churn", "Actual: Churn"],
    columns=["Predicted: No Churn", "Predicted: Churn"])
st.subheader("Confusion Matrix")
st.dataframe(cm_df, use_container_width=True)

# --- Feature Importance ---
st.subheader("Feature Importance")
importance_df = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)
fig1 = px.bar(importance_df, x="feature", y="importance",
              title="What drives churn the most?")
st.plotly_chart(fig1, use_container_width=True)

# --- Live Prediction ---
st.header("Predict Churn for a New Customer")

col1, col2 = st.columns(2)
with col1:
    tenure = st.slider("Tenure (months)", 1, 60, 12)
    num_products = st.slider("Number of Products", 1, 4, 2)
    monthly_charges = st.slider("Monthly Charges ($)", 20, 120, 60)
    total_charges = st.slider("Total Charges ($)", 100, 8000, 1000)

with col2:
    support_calls = st.slider("Support Calls", 0, 10, 2)
    last_login_days = st.slider("Days Since Last Login", 1, 180, 30)
    contract_type = st.selectbox("Contract Type", ["month-to-month", "one-year", "two-year"])
    payment_method = st.selectbox("Payment Method", ["credit card", "bank transfer", "electronic check"])

contract_map = {"month-to-month": 1, "one-year": 0, "two-year": 2}
payment_map = {"bank transfer": 0, "credit card": 1, "electronic check": 2}

input_data = pd.DataFrame([{
    "tenure": tenure,
    "num_products": num_products,
    "monthly_charges": monthly_charges,
    "total_charges": total_charges,
    "support_calls": support_calls,
    "last_login_days": last_login_days,
    "contract_type": contract_map[contract_type],
    "payment_method": payment_map[payment_method]
}])

prediction = model.predict(input_data)[0]
probability = model.predict_proba(input_data)[0][1]

st.subheader("Prediction Result")
if prediction == 1:
    st.error(f"This customer is likely to CHURN — {probability*100:.1f}% churn probability")
else:
    st.success(f"This customer is likely to STAY — {probability*100:.1f}% churn probability")