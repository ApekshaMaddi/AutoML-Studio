"""
Regression Page
Lets the user upload a CSV, preview it, and train an XGBoost
regression model by calling the FastAPI backend's /train_regression endpoint.
"""
import streamlit as st
import pandas as pd
import requests

st.set_page_config(page_title="Regression - AutoML Studio", page_icon="📈")

# The address where our FastAPI backend is running.
import os

# Reads from an environment variable if set (e.g. inside Docker, where the
# backend is reached by its service name, not localhost). Falls back to
# localhost for normal local development.
BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

st.title("📈 Regression")
st.write("Upload a dataset where you want to predict a **number** (e.g. price, temperature, salary).")

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.success(f"File uploaded successfully! Shape: {df.shape[0]} rows, {df.shape[1]} columns")

    st.subheader("Data Preview")
    st.dataframe(df.head())

    st.subheader("Select Target Column")
    st.caption("Note: target column must contain numbers, not text categories.")
    target_column = st.selectbox(
        "Which numeric column do you want to predict?",
        options=df.columns.tolist()
    )

    st.write(f"You selected **{target_column}** as the target.")

    if st.button("Train Model 🚀"):
        with st.spinner("Training model... this may take a few seconds"):
            try:
                uploaded_file.seek(0)
                files = {"file": (uploaded_file.name, uploaded_file, "text/csv")}
                data = {"target_column": target_column}

                response = requests.post(f"{BACKEND_URL}/train_regression", files=files, data=data)

                if response.status_code == 200:
                    result = response.json()
                    metrics = result["metrics"]

                    st.success("Model trained successfully!")

                    col1, col2, col3 = st.columns(3)
                    col1.metric("MAE", metrics["mae"])
                    col2.metric("RMSE", metrics["rmse"])
                    col3.metric("R² Score", metrics["r2_score"])

                    st.caption(
                        "**MAE** = average error in original units. "
                        "**RMSE** = penalizes large errors more. "
                        "**R²** = 1.0 means a perfect fit, 0 means no better than guessing the average."
                    )

                    st.write(
                        f"Trained on **{result['rows_train']}** rows, "
                        f"tested on **{result['rows_test']}** rows "
                        f"(out of {result['rows_total']} total rows)."
                    )

                    # Display SHAP feature importance as a bar chart
                    st.subheader("🔍 Why did the model make these predictions?")
                    st.caption(
                        "SHAP feature importance: higher bars mean that feature "
                        "had a bigger influence on the model's predictions."
                    )
                    importance_df = pd.DataFrame(result["feature_importance"])
                    st.bar_chart(importance_df.set_index("feature"))
                else:
                    st.error(f"Training failed: {response.json().get('detail', 'Unknown error')}")

            except requests.exceptions.ConnectionError:
                st.error(
                    "⚠️ Could not connect to the backend API. "
                    "Make sure FastAPI is running with:\n\n"
                    "`uvicorn backend.main:app --reload --port 8000`"
                )
else:
    st.info("👆 Upload a CSV file to get started.")