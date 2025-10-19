"""make_dataset module placeholder
Functions:
- load_raw_data(path)
- save_processed_data(df, path)
"""

from pathlib import Path
import pandas as pd


def load_raw_data(path: str) -> pd.DataFrame:
    """Load raw data CSV into a DataFrame. Placeholder implementation."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raw data file not found: {path}")
    return pd.read_csv(path)


def save_processed_data(df: pd.DataFrame, path: str) -> None:
    """Save processed DataFrame to CSV."""
    path = Path(path)
    df.to_csv(path, index=False)
