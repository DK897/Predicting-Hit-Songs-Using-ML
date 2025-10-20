# src/models/train_model.py
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# -----------------------------
# Load & Prepare Data
# -----------------------------
def load_and_prepare_data(target_column="target"):
    """
    Load CSV, handle numeric & categorical features,
    scale/encode, and split into train/test.
    """
    data_path = Path("data/raw/spotify_hit_prediction_dataset.csv")
    if not data_path.exists():
        raise FileNotFoundError(f"{data_path} not found")
    
    df = pd.read_csv(data_path)
    df = df.dropna()

    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Identify numeric and categorical columns
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=np.number).columns.tolist()

    # Handle ordinal features (example: decades)
    for col in categorical_cols:
        if set(X[col].unique()).issubset({"60s","70s","80s","90s","2000s","2010s"}):
            mapping = {'60s':1960,'70s':1970,'80s':1980,'90s':1990,'2000s':2000,'2010s':2010}
            X[col] = X[col].map(mapping)
            numeric_cols.append(col)
            categorical_cols.remove(col)

    # ColumnTransformer: scale numeric, one-hot encode categorical
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ])

    X_processed = preprocessor.fit_transform(X)

    # Save preprocessor for future use
    Path("models").mkdir(exist_ok=True)
    joblib.dump(preprocessor, "models/preprocessor.pkl")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42, stratify=y
    )

    return X_train, X_test, y_train, y_test

# -----------------------------
# Classic ML Training
# -----------------------------
def train_classic_models(X_train, X_test, y_train, y_test):
    """
    Train LogisticRegression, RandomForest, GradientBoosting, SVM
    and save trained models.
    """
    Path("models").mkdir(exist_ok=True)

    models = {
        "Logistic_Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random_Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Gradient_Boosting": GradientBoostingClassifier(n_estimators=200, random_state=42),
        "SVM": SVC(probability=True, random_state=42)
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results[name] = acc

        print(f"\n🔹 {name} Accuracy: {acc:.3f}")
        print(classification_report(y_test, y_pred))

        # Save model
        joblib.dump(model, f"models/{name}.pkl")
    
    return results

# -----------------------------
# Plot Results
# -----------------------------
def plot_results(results_dict):
    import matplotlib.pyplot as plt
    names = list(results_dict.keys())
    accs = list(results_dict.values())
    plt.figure(figsize=(8,5))
    plt.bar(names, accs, color="skyblue")
    plt.ylabel("Accuracy")
    plt.title("Classic ML Model Performance")
    plt.ylim(0,1)
    for i, v in enumerate(accs):
        plt.text(i, v + 0.01, f"{v:.2f}", ha="center")
    plt.show()

# -----------------------------
# Neural Network Training
# -----------------------------
class SimpleNN(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super(SimpleNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.net(x)

def train_neural_network(X_train, X_test, y_train, y_test, epochs=50, batch_size=32, lr=0.001):
    X_train_tensor = torch.tensor(X_train.toarray() if hasattr(X_train, "toarray") else X_train, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test.toarray() if hasattr(X_test, "toarray") else X_test, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.values.reshape(-1,1), dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test.values.reshape(-1,1), dtype=torch.float32)

    dataset = TensorDataset(X_train_tensor, y_train_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = SimpleNN(X_train_tensor.shape[1])
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            y_pred = model(xb)
            loss = criterion(y_pred, yb)
            loss.backward()
            optimizer.step()
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} Loss: {loss.item():.4f}")

    # Evaluate
    model.eval()
    with torch.no_grad():
        y_pred_test = model(X_test_tensor)
        y_pred_label = (y_pred_test >= 0.5).int()
        acc = (y_pred_label.squeeze() == y_test_tensor.squeeze()).float().mean()
        print(f"\n🔹 Neural Network Test Accuracy: {acc:.3f}")

    # Save model
    torch.save(model.state_dict(), "models/neural_network.pth")
    return model, acc
