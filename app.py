
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Used Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

# Load dataset and model
data = pd.read_csv("car_data.csv")
model = joblib.load("used_car_price_model.pkl")
results = pd.read_csv("model_comparison.csv")

# Dashboard heading
st.title("🚗 Used Car Price Prediction")
st.write("Machine Learning Based Used Car Price Analysis")

# Display dataset information
col1, col2, col3 = st.columns(3)

col1.metric("Total Cars", len(data))
col2.metric("Total Features", len(data.columns))
col3.metric("Best Model", "Machine Learning")

st.subheader("Dataset Preview")
st.dataframe(data.head(10), use_container_width=True)

st.subheader("Model Comparison")
st.dataframe(results, use_container_width=True)
