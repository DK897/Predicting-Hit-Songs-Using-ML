# src/data/make_dataset.py
import pandas as pd
from pathlib import Path

def load_raw_data():
    """Load raw Spotify dataset"""
    data_path = Path("data/raw/spotify_hit_prediction_dataset.csv")
    df = pd.read_csv(data_path)
    print(f"✅ Loaded dataset with shape: {df.shape}")
    return df

def clean_data(df):
    """Clean dataset by handling missing values and encoding 'decade'"""
    df = df.dropna()
    df["decade"] = df["decade"].astype("category").cat.codes
    print("✅ Cleaned dataset and encoded 'decade'")
    return df

if __name__ == "__main__":
    df = load_raw_data()
    df = clean_data(df)
    df.to_csv("data/processed/spotify_cleaned.csv", index=False)
    print("💾 Saved cleaned dataset to data/processed/spotify_cleaned.csv")
