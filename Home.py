import os
import streamlit as st
import pandas as pd
import numpy as np
import logging
import time
import xgboost as xgb
from dotenv import load_dotenv
from utils import standardize_required_column, generate_features
from llm_service import detect_columns

load_dotenv()

st.set_page_config(page_title="Demand Prediction App", page_icon="📈")
st.title("📁 Dataset Upload, Column Detection & Forecasting")

# Setup logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Sidebar Inputs
st.sidebar.header("Step 1: Upload Your Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload a CSV, Excel, or Parquet file",
    type=["csv", "xls", "xlsx", "parquet"]
)

st.sidebar.header("Step 2: System Configuration")
api_key_configured = bool(os.getenv("OPENROUTER_API_KEY"))
model_configured = bool(os.getenv("MODEL"))

if api_key_configured and model_configured:
    st.sidebar.success("✅ LLM Credentials and Model Found")
else:
    st.sidebar.error("❌ LLM Credentials or Model is missing from your .env file.")
# === Smart Warnings (before preview) ===
if not uploaded_file:
    st.warning("⚠️ Please upload a dataset to begin.")
elif uploaded_file and not api_key_configured:
    st.warning("⚠️ Please configure your OPENROUTER_API_KEY in the .env file to enable automatic column detection.")

# === File Handling ===
if uploaded_file:
    file_ext = uploaded_file.name.split(".")[-1]
    if file_ext == "csv":
        df = pd.read_csv(uploaded_file)
    elif file_ext in ["xls", "xlsx"]:
        df = pd.read_excel(uploaded_file)
    elif file_ext == "parquet":
        df = pd.read_parquet(uploaded_file)
    else:
        st.error("❌ Unsupported file format.")
        df = None

    if df is not None:
        st.session_state["uploaded_df"] = df
        st.subheader("✅ Uploaded Dataset Preview")
        st.dataframe(df)

        # === Column Detection ===
        if api_key_configured and model_configured:
            try:
                with st.status("🔍 Detecting columns using LLM...", expanded=True) as status:
                    date_col, target_col, categorical_col = detect_columns(df)
                    status.update(label="✅ Columns Detected Successfully!", state="complete", expanded=False)

                # Store in session
                if date_col and target_col:
                    st.session_state["date_col"] = date_col
                    st.session_state["target_col"] = target_col
                    st.session_state["categorical_col"] = categorical_col

                    st.success("✅ Required Columns for Forecasting Detected")
                    st.markdown(f"""
                        - **1. Date Column:** `{date_col}`  
                        - **2. Categorical Column:** `{categorical_col}`  
                        - **3. Target Column:** `{target_col}`  
                    """)
                else:
                    st.error("❌ LLM column detection failed. Please check dataset or try again.")
            except Exception as e:
                st.error(f"❌ Error while contacting LLM: {e}")

# === Feature Generation & Forecasting ===
if all(k in st.session_state for k in ['uploaded_df', 'date_col', 'target_col']):
    if st.button("🚀 Generate Features & Go to Forecast Page"):
        with st.spinner("🔄 Generating features..."):
            df = st.session_state["uploaded_df"]
            standardized_df = standardize_required_column(df, st.session_state["date_col"], st.session_state["target_col"])
            df_features = generate_features(standardized_df, target_col='target', feature_days=180)
            st.session_state["standardized_df"] = standardized_df
            st.session_state["df_with_features"] = df_features

        st.success("✅ Features generated successfully!")
        st.switch_page("pages/2_Prediction_and_Charts.py")  # MUST match the title of the target page
        