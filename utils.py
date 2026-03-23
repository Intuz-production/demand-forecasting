import pandas as pd
import numpy as np
import logging
import time
from datetime import timedelta
import holidays
import streamlit as st

@st.cache_data
def standardize_required_column(df: pd.DataFrame, date_col: str, target_col: str) -> pd.DataFrame:
    start_time = time.time()
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    if not all([date_col in df.columns, target_col in df.columns]):
        logging.error("❌ Provided column names not found in DataFrame.")
        return df

    try:
        df = df.rename(columns={date_col: "date", target_col: "target"})
        df["date"] = pd.to_datetime(df["date"], errors='coerce')

        valid_df = df[df["date"].notna()].copy()
        invalid_df = df[df["date"].isna()].copy()

        valid_df = valid_df.sort_values("date").reset_index(drop=True)

        if not invalid_df.empty:
            start_date = valid_df["date"].max() + timedelta(days=1) if not valid_df.empty else pd.Timestamp.today()
            synthetic_dates = [start_date + timedelta(days=i) for i in range(len(invalid_df))]
            invalid_df["date"] = synthetic_dates

        final_df = pd.concat([valid_df, invalid_df], ignore_index=True).sort_values("date").reset_index(drop=True)
        return final_df

    except Exception as e:
        logging.error(f"❌ Error during standardization: {e}")
        return df

    finally:
        logging.info(f"⏱️ Time taken: {round(time.time() - start_time, 2)}s")

@st.cache_data
def generate_features(df, target_col='target', feature_days=180):
    df = df.copy()
    df = df.sort_values("date").reset_index(drop=True)
    latest_date = df['date'].max()
    cutoff_date = latest_date - pd.Timedelta(days=feature_days + 40)
    df = df[df['date'] >= cutoff_date].copy()

    df['year'] = df['date'].dt.year
    df['quarter'] = df['date'].dt.quarter
    df['month'] = df['date'].dt.month
    df['week_of_year'] = df['date'].dt.isocalendar().week
    df['week_of_month'] = (df['date'].dt.day - 1) // 7 + 1
    df['day_of_month'] = df['date'].dt.day
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_of_year'] = df['date'].dt.dayofyear
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

    df['is_month_start'] = df['date'].dt.is_month_start.astype(int)
    df['is_month_end'] = df['date'].dt.is_month_end.astype(int)
    df['is_quarter_start'] = df['date'].dt.is_quarter_start.astype(int)
    df['is_quarter_end'] = df['date'].dt.is_quarter_end.astype(int)
    df['is_year_start'] = df['date'].dt.is_year_start.astype(int)
    df['is_year_end'] = df['date'].dt.is_year_end.astype(int)

    df['days_since_start'] = (df['date'] - df['date'].min()).dt.days
    df['days_until_end'] = (df['date'].max() - df['date']).dt.days

    df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
    df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
    df['quarter_sin'] = np.sin(2 * np.pi * df['quarter'] / 4)
    df['quarter_cos'] = np.cos(2 * np.pi * df['quarter'] / 4)

    if target_col in df.columns:
        for lag in [1, 7, 14, 28]:
            df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)

        for window in [7, 14, 28]:
            df[f'rolling_mean_{window}'] = df[target_col].rolling(window).mean()
            df[f'rolling_std_{window}'] = df[target_col].rolling(window).std()
            df[f'rolling_min_{window}'] = df[target_col].rolling(window).min()
            df[f'rolling_max_{window}'] = df[target_col].rolling(window).max()

        df['cumulative_mean'] = df[target_col].expanding().mean()
        df['cumulative_demand'] = df[target_col].cumsum()

        df['trend_1d'] = df[target_col].diff(1)
        df['trend_7d'] = df[target_col].diff(7)
        df['trend_14d'] = df[target_col].diff(14)

        df['volatility_7d'] = df[target_col].rolling(7).std() / df[target_col].rolling(7).mean()
        df['volatility_14d'] = df[target_col].rolling(14).std() / df[target_col].rolling(14).mean()

        q1 = df[target_col].quantile(0.25)
        q3 = df[target_col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        df['is_outlier'] = ((df[target_col] < lower) | (df[target_col] > upper)).astype(int)

    try:
        us_holidays = holidays.US(years=df['year'].unique())
        holiday_dates = pd.to_datetime(list(us_holidays.keys()))
        df['is_holiday'] = df['date'].dt.normalize().isin(holiday_dates).astype(int)
    except Exception:
        df['is_holiday'] = 0

    df = df.dropna().reset_index(drop=True)

    final_start_date = latest_date - pd.Timedelta(days=feature_days)
    df = df[df['date'] >= final_start_date].copy()

    return df


def generate_future_features(df, periods=30, target_col='target', feature_days=180):
    # Ensure date is datetime
    df['date'] = pd.to_datetime(df['date'])

    # Sort and keep only last `feature_days` for lag/trend features
    df = df.sort_values('date')
    history_df = df.iloc[-feature_days:].copy()

    # Create future date range
    future_dates = pd.date_range(start=history_df['date'].max() + pd.Timedelta(days=1), periods=periods, freq='D')
    future_df = pd.DataFrame({'date': future_dates})

    # Append future dates to history for feature generation
    combined_df = pd.concat([history_df, future_df], ignore_index=True)

    # Generate lag features
    for lag in [1, 7, 14, 28]:
        combined_df[f'{target_col}_lag_{lag}'] = combined_df[target_col].shift(lag)

    # Rolling statistics
    for window in [7, 14, 28]:
        combined_df[f'rolling_mean_{window}'] = combined_df[target_col].shift(1).rolling(window=window).mean()
        combined_df[f'rolling_std_{window}'] = combined_df[target_col].shift(1).rolling(window=window).std()
        combined_df[f'rolling_min_{window}'] = combined_df[target_col].shift(1).rolling(window=window).min()
        combined_df[f'rolling_max_{window}'] = combined_df[target_col].shift(1).rolling(window=window).max()

    # Trend and volatility
    combined_df['trend_1d'] = combined_df[target_col] - combined_df[target_col].shift(1)
    combined_df['trend_7d'] = combined_df[target_col] - combined_df[target_col].shift(7)
    combined_df['trend_14d'] = combined_df[target_col] - combined_df[target_col].shift(14)

    combined_df['volatility_7d'] = combined_df[target_col].shift(1).rolling(7).std()
    combined_df['volatility_14d'] = combined_df[target_col].shift(1).rolling(14).std()

    # Cumulative stats
    combined_df['cumulative_mean'] = combined_df[target_col].expanding().mean()
    combined_df['cumulative_demand'] = combined_df[target_col].cumsum()

    # Outlier flag (simplified example)
    combined_df['is_outlier'] = (
        (combined_df[target_col] > combined_df[target_col].mean() + 3 * combined_df[target_col].std()) |
        (combined_df[target_col] < combined_df[target_col].mean() - 3 * combined_df[target_col].std())
    ).astype(int)

    # Add static time features for future only
    future_part = combined_df[combined_df['date'].isin(future_dates)].copy()

    future_part['year'] = future_part['date'].dt.year
    future_part['quarter'] = future_part['date'].dt.quarter
    future_part['month'] = future_part['date'].dt.month
    future_part['week_of_year'] = future_part['date'].dt.isocalendar().week
    future_part['week_of_month'] = (future_part['date'].dt.day - 1) // 7 + 1
    future_part['day_of_month'] = future_part['date'].dt.day
    future_part['day_of_week'] = future_part['date'].dt.dayofweek
    future_part['day_of_year'] = future_part['date'].dt.dayofyear
    future_part['is_weekend'] = future_part['day_of_week'].isin([5, 6]).astype(int)

    future_part['is_month_start'] = future_part['date'].dt.is_month_start.astype(int)
    future_part['is_month_end'] = future_part['date'].dt.is_month_end.astype(int)
    future_part['is_quarter_start'] = future_part['date'].dt.is_quarter_start.astype(int)
    future_part['is_quarter_end'] = future_part['date'].dt.is_quarter_end.astype(int)
    future_part['is_year_start'] = future_part['date'].dt.is_year_start.astype(int)
    future_part['is_year_end'] = future_part['date'].dt.is_year_end.astype(int)

    future_part['days_since_start'] = (future_part['date'] - df['date'].min()).dt.days
    future_part['days_until_end'] = (df['date'].max() - future_part['date']).dt.days

    future_part['day_of_week_sin'] = np.sin(2 * np.pi * future_part['day_of_week'] / 7)
    future_part['day_of_week_cos'] = np.cos(2 * np.pi * future_part['day_of_week'] / 7)
    future_part['month_sin'] = np.sin(2 * np.pi * future_part['month'] / 12)
    future_part['month_cos'] = np.cos(2 * np.pi * future_part['month'] / 12)
    future_part['day_of_year_sin'] = np.sin(2 * np.pi * future_part['day_of_year'] / 365)
    future_part['day_of_year_cos'] = np.cos(2 * np.pi * future_part['day_of_year'] / 365)
    future_part['quarter_sin'] = np.sin(2 * np.pi * future_part['quarter'] / 4)
    future_part['quarter_cos'] = np.cos(2 * np.pi * future_part['quarter'] / 4)

    try:
        us_holidays = holidays.US(years=future_part['year'].unique())
        holiday_dates = pd.to_datetime(list(us_holidays.keys()))
        future_part['is_holiday'] = future_part['date'].dt.normalize().isin(holiday_dates).astype(int)
    except Exception:
        future_part['is_holiday'] = 0

    return future_part