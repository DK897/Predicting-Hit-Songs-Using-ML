"""build_features placeholder
Functions:
- create_features(df)
"""

import pandas as pd


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return DataFrame with simple example features added."""
    df = df.copy()
    # placeholder feature
    df['length_squared'] = df.index.to_series().astype(float) ** 2
    return df
