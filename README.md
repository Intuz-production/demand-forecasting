## About Intuz
This library is maintained by [Intuz](https://www.intuz.com/)— an AI-first software development company specializing in [Machine Learning Development](https://www.intuz.com/machine-learning-development-services) and "[Custom AI Development](https://www.intuz.com/custom-ai-development)"
 

# Demand Forecasting Application

A Streamlit application for demand prediction that automatically processes datasets, detects key columns using the LLM via OpenRouter, engineers time-series features, and predicts future demand using an XGBoost model.

## Features

- **Multi-format File Uploads**: Supports `.csv`, `.xls`, `.xlsx`, and `.parquet` datasets.
- **Smart Column Detection**: Uses the `openrouter` LLM API to intelligently identify date, demand (target), and categorical group columns.
- **Advanced Feature Engineering**: 
  - Dynamic time-series features (lags, rolling averages, continuous/cumulative means).
  - Volatility and outlier detection.
  - Trigonometric date features and dynamic U.S. holiday handling.
- **Visual Analytics**: Interactive prediction visualizations and 7-Day forecasting charts using Plotly.
- **Machine Learning**: Utilizes a pre-trained XGBoost model to rapidly forecast future trends.

## Prerequisites

Ensure you have the following installed:
- Python 3.8+
- [Streamlit](https://streamlit.io/)

You will also need an [OpenRouter API Key](https://openrouter.ai/) for the automated column detection feature.

## Installation

1. Clone or download the repository to your local machine.
2. Install the required dependencies:

```bash
uv sync 
```

## Usage

1. **Launch the Application**: run the following command in your terminal from the project root:
   ```bash
   uv run main.py
   ```
2. **Provide your API Key**: Enter your **OpenRouter** API Key and Model in the .env file.
3. **Upload Dataset**: Upload your sales, demand, or transactional dataset preferable (bus dataset such as ).
4. **Feature Generation**: Wait for the app to detect required columns automatically and then click "Generate Features & Go to Forecast Page".
5. **View Predictions**: The system will present interactive charts of historical fits alongside a 7-Day future forecast.

## Project Structure

- `Home.py`: Main Streamlit file, handles file uploads and LLM column detection routing.
- `utils.py`: Contains core utility functions for DataFrame standardization and comprehensive feature abstraction.
- `llm_service.py` : Contains the requests for LLM services using OpenRouter.
- `pages/2_Prediction_and_Charts.py`: Handles model predictions and render interactive forecasting charts.
- `xgboost_model.json`: Locally maintained, pre-trained XGBoost regression model.
