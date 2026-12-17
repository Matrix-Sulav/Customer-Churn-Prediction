"""Download data, create EDA, and fit model candidates."""
import argparse
import json
from pathlib import Path
from src.data_preprocessing import load_data, inspect_data
from src.exploratory_analysis import create_eda
from src.model_training import train

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-data", action="store_true", help="Download dataset if missing")
    args = parser.parse_args()
    data = load_data(download=args.download_data)
    print("Data checks:", json.dumps(inspect_data(data), indent=2, default=str))
    print("EDA summary:", json.dumps(create_eda(data, ROOT / "reports" / "figures"), indent=2))
    report = train(data)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
