import streamlit as st
import joblib
import numpy as np

# Load the trained XGBoost model
model = joblib.load("sales_model.pkl")

# Streamlit UI
st.set_page_config(page_title="Retail Sales Forecasting App", layout="centered")
st.title("📈 Retail Sales Forecasting")
st.markdown("Predict the next day's sales by entering previous sales trends.")

# Inputs
prev_day = st.number_input("🧾 Previous Day Sales (₹)", min_value=0.0, format="%.2f")
avg_7day = st.number_input("📊 7-Day Average Sales (₹)", min_value=0.0, format="%.2f")

# Prediction
if st.button("🔮 Predict Sales"):
    features = np.array([[prev_day, avg_7day]])
    prediction = model.predict(features)[0]
    st.success(f"Predicted Next Day Sales: ₹{prediction:.2f}")
