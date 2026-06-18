"""
Time-Series Page
Lets the user upload time-based data and forecast future values
by calling the FastAPI backend's /train_timeseries endpoint.
"""
import streamlit as st
import pandas as pd
import requests

st.set_page_config(page_title="Time-Series - AutoML Studio", page_icon="⏱️")

import os

# Reads from an environment variable if set (e.g. inside Docker, where the
# backend is reached by its service name, not localhost). Falls back to
# localhost for normal local development.
BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

st.title("⏱️ Time-Series Forecasting")
st.write("Upload time-based data to forecast future values (e.g. next month's sales).")
st.caption("Your CSV needs a date column and a numeric value column, sorted or unsorted - we'll sort it for you.")

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.success(f"File uploaded successfully! Shape: {df.shape[0]} rows, {df.shape[1]} columns")

    st.subheader("Data Preview")
    st.dataframe(df.head())

    st.subheader("Select Columns")
    col1, col2 = st.columns(2)
    with col1:
        date_column = st.selectbox("Which column is the date?", options=df.columns.tolist())
    with col2:
        value_column = st.selectbox(
            "Which column do you want to forecast?",
            options=[c for c in df.columns if c != date_column]
        )

    forecast_periods = st.slider("How many future periods to forecast?", min_value=1, max_value=24, value=5)

    if st.button("Forecast 🚀"):
        with st.spinner("Fitting time-series model..."):
            try:
                uploaded_file.seek(0)
                files = {"file": (uploaded_file.name, uploaded_file, "text/csv")}
                data = {
                    "date_column": date_column,
                    "value_column": value_column,
                    "forecast_periods": forecast_periods
                }

                response = requests.post(f"{BACKEND_URL}/train_timeseries", files=files, data=data)

                if response.status_code == 200:
                    result = response.json()

                    st.success("Forecast generated successfully!")

                    forecast_df = pd.DataFrame({
                        "Period": [f"+{i+1}" for i in range(len(result["forecast"]))],
                        "Forecasted Value": result["forecast"]
                    })

                    st.subheader("Forecasted Values")
                    st.dataframe(forecast_df, hide_index=True)
                    st.line_chart(forecast_df.set_index("Period"))

                    st.write(f"Model trained using **{result['rows_used']}** historical data points.")
                else:
                    st.error(f"Forecasting failed: {response.json().get('detail', 'Unknown error')}")

            except requests.exceptions.ConnectionError:
                st.error(
                    "⚠️ Could not connect to the backend API. "
                    "Make sure FastAPI is running with:\n\n"
                    "`uvicorn backend.main:app --reload --port 8000`"
                )
else:
    st.info("👆 Upload a CSV file to get started.")