"""train_model placeholder
Functions:
- train(X, y)
"""
from typing import Any


def train(X: Any, y: Any) -> Any:
    """Placeholder train function that returns a dummy model."""
    class DummyModel:
        def predict(self, X):
            return [0 for _ in range(len(X))]
    return DummyModel()
