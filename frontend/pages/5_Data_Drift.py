"""
Data Drift Detection Page
Lets the user upload two datasets - the original training data and new
incoming data - and checks whether the new data has drifted statistically
by calling the FastAPI backend's /check_drift endpoint.
"""
import streamlit as st
import pandas as pd
import requests

st.set_page_config(page_title="Data Drift - AutoML Studio", page_icon="📡")

import os

# Reads from an environment variable if set (e.g. inside Docker, where the
# backend is reached by its service name, not localhost). Falls back to
# localhost for normal local development.
BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

st.title("📡 Data Drift Detection")
st.write(
    "Upload your **original training data** and your **new/incoming data** "
    "to check if the new data looks statistically different. If it does, "
    "your model may need to be retrained."
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Reference Data")
    st.caption("The data your model was originally trained on")
    reference_file = st.file_uploader("Upload reference CSV", type=["csv"], key="reference")
    if reference_file is not None:
        ref_df = pd.read_csv(reference_file)
        st.dataframe(ref_df.head(), height=200)

with col2:
    st.subheader("Current Data")
    st.caption("New data you want to check for drift")
    current_file = st.file_uploader("Upload current CSV", type=["csv"], key="current")
    if current_file is not None:
        cur_df = pd.read_csv(current_file)
        st.dataframe(cur_df.head(), height=200)

if reference_file is not None and current_file is not None:
    if st.button("Check for Drift 🚀"):
        with st.spinner("Comparing datasets..."):
            try:
                reference_file.seek(0)
                current_file.seek(0)
                files = {
                    "reference_file": (reference_file.name, reference_file, "text/csv"),
                    "current_file": (current_file.name, current_file, "text/csv")
                }

                response = requests.post(f"{BACKEND_URL}/check_drift", files=files)

                if response.status_code == 200:
                    result = response.json()
                    summary = result["overall_summary"]

                    st.success("Drift check complete!")

                    drift_share_pct = summary["drifted_column_share"] * 100

                    if drift_share_pct >= 50:
                        st.error(
                            f"⚠️ Significant drift detected! "
                            f"{int(summary['drifted_column_count'])} out of "
                            f"{len(result['columns_compared'])} columns have drifted "
                            f"({drift_share_pct:.0f}%). Consider retraining your model."
                        )
                    elif drift_share_pct > 0:
                        st.warning(
                            f"⚠️ Some drift detected: "
                            f"{int(summary['drifted_column_count'])} out of "
                            f"{len(result['columns_compared'])} columns have drifted "
                            f"({drift_share_pct:.0f}%)."
                        )
                    else:
                        st.success("✅ No drift detected. Your data distributions look stable.")

                    st.subheader("Column-by-Column Breakdown")
                    drift_df = pd.DataFrame(result["column_drift"])
                    drift_df["drifted"] = drift_df["drifted"].map({True: "🔴 Drifted", False: "🟢 Stable"})
                    st.dataframe(drift_df, hide_index=True)

                    st.caption(
                        "**p-value** comes from a statistical test comparing the two distributions. "
                        "A low p-value (typically below 0.05) means the new data is unlikely to come "
                        "from the same distribution as the original data - i.e. it has drifted."
                    )
                else:
                    st.error(f"Drift check failed: {response.json().get('detail', 'Unknown error')}")

            except requests.exceptions.ConnectionError:
                st.error(
                    "⚠️ Could not connect to the backend API. "
                    "Make sure FastAPI is running with:\n\n"
                    "`uvicorn backend.main:app --reload --port 8000`"
                )
else:
    st.info("👆 Upload both files to compare them.")