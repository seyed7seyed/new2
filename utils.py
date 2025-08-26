# utils.py
import pandas as pd

def load_data_from_url(url: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(url)
        return df
    except Exception as e:
        raise ValueError(f"Failed to load data from URL: {e}")

def load_data_from_file(uploaded_file) -> pd.DataFrame:
    try:
        df = pd.read_csv(uploaded_file)
        return df
    except Exception as e:
        raise ValueError(f"Failed to load uploaded file: {e}")
