import os
from dotenv import load_dotenv

load_dotenv()

# Try to read from Streamlit secrets if running in Streamlit Cloud
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", "")
DATA_DIR = os.getenv("DATA_DIR", "data")

try:
    import streamlit as st  # type: ignore

    if not NEWSAPI_KEY:
        NEWSAPI_KEY = st.secrets.get("NEWSAPI_KEY", NEWSAPI_KEY)
    if DATA_DIR == "data":
        DATA_DIR = st.secrets.get("DATA_DIR", DATA_DIR)
except Exception:
    pass

RAW_DATA_PATH = os.path.join(DATA_DIR, "raw_news.csv")
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, "processed_news.csv")
MODEL_DIR = os.path.join("models")
MODEL_PATH = os.path.join(MODEL_DIR, "sentiment_model.joblib")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
