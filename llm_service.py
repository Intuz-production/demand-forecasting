import os
import requests
import logging
import time

logger = logging.getLogger(__name__)

def detect_columns(df, api_key=None, model=None):
    """
    Detects required time series forecasting columns using Mistral LLM via OpenRouter.
    """
    if not api_key:
        api_key = os.getenv("OPENROUTER_API_KEY")
    if not model:
        model = os.getenv("MODEL")
    
    if not api_key:
        raise ValueError("OpenRouter API key is missing. Please configure OPENROUTER_API_KEY in your .env file.")
    if not model:
        raise ValueError("Model is missing. Please configure MODEL in your .env file.")

    sample_data = df.head(2).to_string()
    column_dtypes = "\n".join([f"{col}: {df[col].dtype}" for col in df.columns])

    prompt = f"""
    You are an expert time series data scientist specializing in demand forecasting.

    Given the dataset sample and column metadata below, you must identify exactly:

    1. The column containing date or timestamp information.  
    2. The column representing the demand (numeric target).  
    3. The categorical grouping column (e.g. product, region, etc).  

    Format:
    date_column: <column_name>
    target_column: <column_name>
    categorical_column: <column_name>

    Column types:
    {column_dtypes}

    Column names:
    {', '.join(df.columns)}

    Sample data:
    {sample_data}
    """

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}]
    }

    max_retries = 3
    retry_delay = 2

    for attempt in range(max_retries):
        try:
            response = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload, timeout=30)
            response.raise_for_status()
            result = response.json()["choices"][0]["message"]["content"].strip()
            break
        except requests.exceptions.HTTPError as e:
            if response.status_code == 429 and attempt < max_retries - 1:
                logger.warning(f"Rate limited (429). Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
                retry_delay *= 2  # exponential backoff
                continue
            logger.error(f"Network error calling OpenRouter API: {e}")
            raise RuntimeError(f"Failed to connect to LLM: {e}")
        except requests.exceptions.RequestException as e:
            logger.error(f"Network error calling OpenRouter API: {e}")
            raise RuntimeError(f"Failed to connect to LLM: {e}")
        except (KeyError, IndexError) as e:
            logger.error(f"Unexpected response format from OpenRouter API: {response.text}")
            raise RuntimeError(f"Unexpected API response structure: {e}")

    # Parse LLM response
    date_col, target_col, categorical_col = None, None, None
    for line in result.splitlines():
        if "date_column" in line.lower():
            date_col = line.split(":", 1)[1].strip()
        elif "target_column" in line.lower():
            target_col = line.split(":", 1)[1].strip()
        elif "categorical_column" in line.lower():
            categorical_col = line.split(":", 1)[1].strip()

    return date_col, target_col, categorical_col
