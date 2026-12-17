"""Dataset loading and schema checks for IBM Telco churn data."""
from pathlib import Path
import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
TARGET = "Churn"
ID_COLUMN = "customerID"


def load_data(path: str | Path | None = None, download: bool = True) -> pd.DataFrame:
    """Load CSV from path, otherwise from data/; optionally download if absent."""
    path = Path(path) if path else Path(__file__).resolve().parents[1] / "data" / "Telco-Customer-Churn.csv"
    if not path.exists() and download:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.read_csv(DATA_URL)
        frame.to_csv(path, index=False)
    elif path.exists():
        frame = pd.read_csv(path)
    else:
        raise FileNotFoundError(f"Dataset not found at {path}. Run python train.py --download-data.")
    return clean_data(frame)


def clean_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic data fixes; statistical transforms belong in the pipeline."""
    data = frame.copy()
    data.columns = data.columns.str.strip()
    data = data.drop_duplicates()
    if ID_COLUMN in data:
        data = data.drop(columns=ID_COLUMN)
    if TARGET not in data:
        raise ValueError(f"Required target column '{TARGET}' is missing.")
    data[TARGET] = data[TARGET].map({"Yes": 1, "No": 0}).fillna(data[TARGET])
    data[TARGET] = pd.to_numeric(data[TARGET], errors="raise").astype(int)
    if "TotalCharges" in data:
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"].replace(" ", pd.NA), errors="coerce")
    return data


def inspect_data(frame: pd.DataFrame) -> dict:
    """Return concise data quality diagnostics."""
    return {"shape": frame.shape, "duplicates": int(frame.duplicated().sum()),
            "missing": frame.isna().sum().to_dict(), "dtypes": frame.dtypes.astype(str).to_dict()}
