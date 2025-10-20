import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import joblib

def prepare_features():
    """Load cleaned data, split, and scale features."""
    df = pd.read_csv("data/processed/spotify_cleaned.csv")

    # Separate features/target
    X = df.drop("target", axis=1)
    y = df["target"]

    # Coerce all columns that look numeric to numeric dtype; non-convertible -> NaN
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    # If 'decade' is present and stored like '60s', map to numeric decade (e.g., '60s'->1960)
    if "decade" in X.columns:
        def _decade_to_year(d):
            if pd.isna(d):
                return d
            s = str(d).strip()
            if s.endswith("s") and s[:-1].isdigit():
                # e.g. '60s' -> 1960 (assume 1900s for 20th century data)
                return 1900 + int(s[:-1])
            try:
                return int(s)
            except Exception:
                return pd.NA
        X["decade"] = X["decade"].apply(_decade_to_year)

    # Impute numeric NaNs with column medians to avoid passing strings to scaler
    X = X.fillna(X.median(numeric_only=True))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    Path("models").mkdir(exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")

    print(f"✅ Features prepared: {X_train.shape[0]} train, {X_test.shape[0]} test samples")
    return X_train_scaled, X_test_scaled, y_train, y_test

if __name__ == "__main__":
    prepare_features()
