import subprocess
import sys
import os
from dotenv import load_dotenv

def main():
    """Runs the Streamlit application."""
    load_dotenv()  # Load environment variables from .env
    
    # Prevent Python from writing .pyc files and __pycache__ directories
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    
    print("Starting Demand Forecasting App...")
    try:
        # Uses the current Python executable to ensure it runs within the virtual environment (e.g., uv's .venv)
        # Adding -B flag to disable pyc generation in the streamlit process
        subprocess.run([sys.executable, "-B", "-m", "streamlit", "run", "Home.py"], check=True)
    except KeyboardInterrupt:
        print("\nApp stopped by user.")
    except Exception as e:
        print(f"Error starting the app: {e}")

if __name__ == "__main__":
    main()
