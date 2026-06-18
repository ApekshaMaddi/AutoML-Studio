"""
Classification Page
Lets the user upload a CSV, preview it, and train a real model
by calling the FastAPI backend's /train endpoint.
"""
import streamlit as st
import pandas as pd
import requests

st.set_page_config(page_title="Classification - AutoML Studio", page_icon="📊")

import os

# The address where our FastAPI backend is running. Reads from an
# environment variable if set (e.g. inside Docker, where the backend is
# reached by its service name, not localhost). Falls back to localhost
# for normal local development: uvicorn backend.main:app --port 8000
BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

st.title("📊 Classification")
st.write("Upload a dataset where you want to predict a **category** (e.g. Yes/No, Spam/Not Spam).")

# File uploader widget - returns None until a file is uploaded
uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    # Read the uploaded CSV into a pandas DataFrame
    df = pd.read_csv(uploaded_file)

    st.success(f"File uploaded successfully! Shape: {df.shape[0]} rows, {df.shape[1]} columns")

    # Show a preview of the first few rows
    st.subheader("Data Preview")
    st.dataframe(df.head())

    # Let user pick the target column (the thing we want to predict)
    st.subheader("Select Target Column")
    target_column = st.selectbox(
        "Which column do you want to predict?",
        options=df.columns.tolist()
    )

    st.write(f"You selected **{target_column}** as the target.")

    # When the user clicks this button, we send the file + target column
    # to the FastAPI backend's /train endpoint and display the results.
    if st.button("Train Model 🚀"):
        # Show a spinner while the request is in progress, since training takes a moment
        with st.spinner("Training model... this may take a few seconds"):
            try:
                # We need to reset the file pointer to the beginning before sending it,
                # because Streamlit already read it once above for the preview.
                uploaded_file.seek(0)

                # requests needs the file as a tuple: (filename, file_object, content_type)
                files = {"file": (uploaded_file.name, uploaded_file, "text/csv")}
                data = {"target_column": target_column}

                response = requests.post(f"{BACKEND_URL}/train", files=files, data=data)

                if response.status_code == 200:
                    result = response.json()
                    metrics = result["metrics"]

                    st.success("Model trained successfully!")

                    # Display the 4 metrics as side-by-side number cards
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Accuracy", metrics["accuracy"])
                    col2.metric("Precision", metrics["precision"])
                    col3.metric("Recall", metrics["recall"])
                    col4.metric("F1 Score", metrics["f1_score"])

                    st.write(
                        f"Trained on **{result['rows_train']}** rows, "
                        f"tested on **{result['rows_test']}** rows "
                        f"(out of {result['rows_total']} total rows)."
                    )

                    # Display SHAP feature importance as a bar chart, so the
                    # user can see which columns mattered most to the model.
                    st.subheader("🔍 Why did the model make these predictions?")
                    st.caption(
                        "SHAP feature importance: higher bars mean that feature "
                        "had a bigger influence on the model's predictions."
                    )
                    importance_df = pd.DataFrame(result["feature_importance"])
                    st.bar_chart(importance_df.set_index("feature"))
                else:
                    # The backend returned an error (e.g. bad column name)
                    st.error(f"Training failed: {response.json().get('detail', 'Unknown error')}")

            except requests.exceptions.ConnectionError:
                # This happens if the FastAPI server isn't running
                st.error(
                    "⚠️ Could not connect to the backend API. "
                    "Make sure FastAPI is running with:\n\n"
                    "`uvicorn backend.main:app --reload --port 8000`"
                )
else:
    st.info("👆 Upload a CSV file to get started.")