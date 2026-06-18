"""
Clustering Page
Lets the user upload data and discover natural groups
by calling the FastAPI backend's /train_clustering endpoint.
"""
import streamlit as st
import pandas as pd
import requests

st.set_page_config(page_title="Clustering - AutoML Studio", page_icon="🔍")

import os

# Reads from an environment variable if set (e.g. inside Docker, where the
# backend is reached by its service name, not localhost). Falls back to
# localhost for normal local development.
BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

st.title("🔍 Clustering")
st.write("Upload data to discover natural groups (e.g. customer segments).")
st.caption("Only numeric columns are used for clustering - text columns are automatically ignored.")

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.success(f"File uploaded successfully! Shape: {df.shape[0]} rows, {df.shape[1]} columns")

    st.subheader("Data Preview")
    st.dataframe(df.head())

    n_clusters = st.slider("How many groups (clusters) do you want?", min_value=2, max_value=10, value=3)

    if st.button("Find Clusters 🚀"):
        with st.spinner("Running clustering..."):
            try:
                uploaded_file.seek(0)
                files = {"file": (uploaded_file.name, uploaded_file, "text/csv")}
                data = {"n_clusters": n_clusters}

                response = requests.post(f"{BACKEND_URL}/train_clustering", files=files, data=data)

                if response.status_code == 200:
                    result = response.json()

                    st.success("Clustering complete!")

                    st.metric("Silhouette Score", result["silhouette_score"])
                    st.caption(
                        "Silhouette score ranges from -1 to 1. "
                        "Closer to 1 means well-separated, distinct clusters."
                    )

                    st.write(f"Columns used for clustering: {', '.join(result['columns_used'])}")

                    # Attach the cluster labels back onto the original data for display
                    result_df = df.copy()
                    result_df["Cluster"] = result["cluster_labels"]

                    st.subheader("Data with Cluster Assignments")
                    st.dataframe(result_df)

                    st.subheader("Cluster Sizes")
                    st.bar_chart(result_df["Cluster"].value_counts().sort_index())
                else:
                    st.error(f"Clustering failed: {response.json().get('detail', 'Unknown error')}")

            except requests.exceptions.ConnectionError:
                st.error(
                    "⚠️ Could not connect to the backend API. "
                    "Make sure FastAPI is running with:\n\n"
                    "`uvicorn backend.main:app --reload --port 8000`"
                )
else:
    st.info("👆 Upload a CSV file to get started.")