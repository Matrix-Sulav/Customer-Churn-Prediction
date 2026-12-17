"""Safe prediction helpers for one customer row."""
from pathlib import Path
import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best_model.joblib"


def load_model(path: str | Path = MODEL_PATH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}. Train it with python train.py first.")
    return joblib.load(path)


def predict_customer(customer: dict, model=None) -> dict:
    if not isinstance(customer, dict) or not customer:
        raise ValueError("Customer details must be a non-empty dictionary.")
    model = model or load_model()
    expected = list(model.feature_names_in_)
    missing = sorted(set(expected) - set(customer))
    extra = sorted(set(customer) - set(expected))
    if missing or extra:
        raise ValueError(f"Input columns do not match. Missing: {missing}; unexpected: {extra}.")
    row = pd.DataFrame([{name: customer[name] for name in expected}])
    probability = float(model.predict_proba(row)[0, 1])
    label = int(probability >= 0.5)
    risk = "Low" if probability < 0.30 else "Medium" if probability < 0.60 else "High"
    return {"prediction": "Churn" if label else "Retain", "probability": probability, "risk": risk}
