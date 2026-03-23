import streamlit as st
import numpy as np
import pandas as pd
import xgboost as xgb
import plotly.graph_objs as go
from utils import standardize_required_column, generate_features, generate_future_features

st.set_page_config(page_title="Demand Prediction & Visualization", page_icon="📈")

st.title("📈 Demand Prediction & Visualization")

@st.cache_resource
def load_xgboost_model():
    m = xgb.XGBRegressor()
    m.load_model("xgboost_model_17_04_25.json")
    return m

model = load_xgboost_model()

def get_dynamic_features(target_col='target'):
    date_features = [
        'year', 'quarter', 'month', 'week_of_year', 'week_of_month', 'day_of_month', 'day_of_week', 'day_of_year',
        'is_weekend', 'is_month_start', 'is_month_end', 'is_quarter_start', 'is_quarter_end',
        'is_year_start', 'is_year_end', 'days_since_start', 'days_until_end',
        'day_of_week_sin', 'day_of_week_cos', 'month_sin', 'month_cos',
        'day_of_year_sin', 'day_of_year_cos', 'quarter_sin', 'quarter_cos'
    ]
    lag_features = [f'target_lag_{i}' for i in [1, 7, 14, 28]]
    rolling = [f'rolling_{stat}_{window}' for stat in ['mean', 'std', 'min', 'max'] for window in [7, 14, 28]]
    trends = [f'trend_{i}d' for i in [1, 7, 14]]
    vol = [f'volatility_{i}d' for i in [7, 14]]
    expand = ['cumulative_mean', 'cumulative_demand']
    misc = ['is_outlier', 'is_holiday']
    return date_features + lag_features + rolling + trends + vol + expand + misc

# Automatically trigger standardization and feature generation if columns are detected
if all(key in st.session_state for key in ["uploaded_df", "date_col", "target_col"]):
    if 'df_with_features' not in st.session_state:
        with st.spinner("📏 Standardizing data and generating features in the background..."):
            df = st.session_state['uploaded_df']
            standardized_df = standardize_required_column(df, st.session_state['date_col'], st.session_state['target_col'])
            st.session_state['standardized_df'] = standardized_df
            df_features = generate_features(standardized_df, target_col='target', feature_days=180)
            st.session_state['df_with_features'] = df_features

if 'df_with_features' in st.session_state:
    df = st.session_state['df_with_features'].copy()
    categorical_col = st.session_state.get('categorical_col', None)

    if categorical_col and categorical_col in df.columns:
        categories = df[categorical_col].unique()
        selected_category = st.selectbox("🔀 Select Category for Forecasting:", options=categories)
        df = df[df[categorical_col] == selected_category].copy()

    features = get_dynamic_features()

    x_test = df[features].dropna()
    df = df.loc[x_test.index].copy()
    predictions = model.predict(x_test)

    df['predicted_target'] = np.where(
        predictions - np.floor(predictions) >= 0.5,
        np.ceil(predictions),
        np.floor(predictions)
    )

    st.subheader("📊 Prediction Results")
    preview_cols = ['date', 'target', 'predicted_target'] + ([categorical_col] if categorical_col else [])
    preview_df = df[preview_cols].rename(columns={
        'date': 'Date',
        'target': 'Actual Demand',
        'predicted_target': 'Predicted Demand'
    })
    st.dataframe(preview_df)

    # === Future Forecasting ===
    st.subheader("🔮 Future Demand Prediction (7-Day Forecast)")
    forecast_days = 7  # Fixed 7-day forecast

    if True:
        latest_df = st.session_state['standardized_df']
        future_df = generate_future_features(latest_df, periods=forecast_days)

        future_features = future_df[features]
        future_preds = model.predict(future_features)

        future_df['predicted_target'] = np.where(
            future_preds - np.floor(future_preds) >= 0.5,
            np.ceil(future_preds),
            np.floor(future_preds)
        )

        future_df['Actual Demand'] = np.nan
        future_df['Date'] = future_df['date']
        future_df = future_df[['Date', 'Actual Demand', 'predicted_target']]
        future_df = future_df.rename(columns={'predicted_target': 'Predicted Demand'})

        # Prepare historical predictions
        history_df = preview_df.copy()
        history_df['Date'] = pd.to_datetime(history_df['Date'])

        # Combine both for visualization
        combined_df = pd.concat([history_df, future_df], ignore_index=True)
        combined_df = combined_df.set_index("Date")

        # Plotly visualization
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=combined_df.index, y=combined_df["Actual Demand"],
            mode='lines+markers', name='Actual Demand',
            line=dict(color='blue')
        ))
        fig.add_trace(go.Scatter(
            x=combined_df.index, y=combined_df["Predicted Demand"],
            mode='lines+markers', name='Predicted Demand',
            line=dict(color='orange', dash='dot')
        ))

        fig.update_layout(
            title="📉 7-Day Forecast Prediction",
            xaxis_title="Date",
            yaxis_title="Demand",
            legend=dict(x=0, y=1),
            template="plotly_white"
        )

        st.plotly_chart(fig, width="stretch")

else:
    st.warning("⚠️ No features found. Upload data and detect columns to continue.")