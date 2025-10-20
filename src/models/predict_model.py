# src/models/predict_model.py
"""
Predict using classic ML or PyTorch model
"""
from typing import Any
import torch
import numpy as np

def predict(model: Any, X: np.ndarray, pytorch_model=False):
    if pytorch_model:
        model.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            y_pred = model(X_tensor)
            return (y_pred >= 0.5).int().numpy()
    else:
        return model.predict(X)
