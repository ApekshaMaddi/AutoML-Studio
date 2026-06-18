"""
AutoML Studio - Home Page
This is the landing page users see first. It explains what the app does
and lets them know which page to go to based on their ML task.
"""
import streamlit as st

# Page configuration - this controls the browser tab title and layout
st.set_page_config(
    page_title="AutoML Studio",
    page_icon="🤖",
    layout="wide"
)

# Main title and description
st.title("🤖 AutoML Studio")
st.markdown("""
### A No-Code Machine Learning Platform

Welcome! This tool lets you build, train, and explain machine learning
models without writing a single line of code.

**How it works:**
1. Pick your task from the sidebar (Classification, Regression, Time-Series, or Clustering)
2. Upload your CSV dataset
3. Select your target column
4. Click train — and get results, metrics, and explanations instantly
""")

st.divider()

# Show the 4 available tasks as cards using columns
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.subheader("📊 Classification")
    st.write("Predict categories — e.g. spam vs not spam")

with col2:
    st.subheader("📈 Regression")
    st.write("Predict numbers — e.g. house prices")

with col3:
    st.subheader("⏱️ Time-Series")
    st.write("Forecast future values — e.g. sales next month")

with col4:
    st.subheader("🔍 Clustering")
    st.write("Group similar data — e.g. customer segments")

st.divider()
st.info("👈 Use the sidebar to navigate to a task and get started!")