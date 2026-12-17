# Telco Customer Churn Prediction

An end-to-end, CPU-friendly machine learning project that estimates which IBM Telco customers may churn. It demonstrates data checks, exploratory analysis, leakage-safe preprocessing, stratified validation, model comparison, held-out evaluation, reusable predictions, and a Streamlit dashboard. No performance result is claimed until you train it locally.

## Problem and objectives

Telecom teams need to identify customers who may leave so they can prioritize retention research and outreach. This project compares interpretable Logistic Regression with Decision Tree and Random Forest. The default selection criterion is mean five-fold training ROC-AUC; operational thresholds should be chosen with business costs and capacity in mind. Predictions are associations, not causal explanations or guaranteed outcomes.

## Dataset

IBM Telco Customer Churn CSV: [source dataset](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv). The app and training command download it into `data/` when needed. Customer identifiers are dropped. `TotalCharges` is converted to numeric; blank values and any other missing feature values are imputed inside the training pipeline.

## Architecture

```text
Customer-Churn-Prediction/
├── app.py                     Streamlit dashboard and input form
├── train.py                   Data download, EDA, training entry point
├── data/                      Downloaded CSV (ignored by Git)
├── models/                    Trained pipeline and metrics (generated)
├── notebooks/                 Reproducible exploratory analysis notebook
├── reports/figures/           EDA visualizations (generated)
├── src/
│   ├── data_preprocessing.py  Loading, cleaning, data checks
│   ├── exploratory_analysis.py EDA figures and summary
│   ├── model_training.py      Pipelines, CV tuning and final test report
│   └── prediction.py          Model loading and safe single-row inference
├── requirements.txt
├── tests/test_project.py      Data, input, loading and inference checks
├── LICENSE
└── README.md
```

Preprocessing (imputation, one-hot encoding, scaling) is fitted inside a scikit-learn Pipeline during each cross-validation fold. `TotalCharges` parsing is deterministic; any resulting missing values are imputed only within the training pipeline. The stratified test partition is not used for tuning or model selection. A threshold of 0.5 is used for the reported classification metrics; the probability ranking can support later cost-sensitive threshold selection. Class weights address the class imbalance without resampling the validation data.

## Install and run (Windows PowerShell)

Install Python 3.10 or newer, then from this folder:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Train, downloading the CSV if it is not already present:

```powershell
python train.py --download-data
```

This writes `models/best_model.joblib`, `models/metrics.json`, and EDA images under `reports/figures/`. It reports actual metrics from your run. Then start the dashboard:

```powershell
streamlit run app.py
```

To download data alone, run `python -c "from src.data_preprocessing import load_data; load_data(download=True)"`.

## Evaluation and interpretation

The training script compares Logistic Regression, Decision Tree, and Random Forest using five-fold stratified CV and tunes a small parameter grid. The model with the best mean training-fold ROC-AUC is refit on the full training partition, then evaluated once on the held-out partition. `metrics.json` records the five CV metrics for every candidate plus the winner's held-out metrics, confusion matrix, ROC points, PR points, permutation importance, and chosen parameters. Accuracy alone is inadequate when churners are fewer: a classifier that labels everyone retained can look accurate while finding no churners. Review recall (missed-churn cost), precision (outreach efficiency), ROC-AUC, and the confusion matrix together.

EDA plots cover churn distribution and rate by contract, payment method and internet service; tenure and monthly charge distributions; numeric correlations. Correlations and permutation importance are associations, not evidence that a feature causes churn. SHAP is omitted from the default install to keep the app lightweight. The baseline avoids extra engineered bins because the tree candidates can learn nonlinear splits from raw numeric inputs; retain additional features only if training-fold validation supports them.

## Tests and validation

Run after installing the requirements and training:

```powershell
python -m unittest discover -s tests -v
```

The tests check cleaning, invalid input, model artifact loading and a complete prediction result. To manually check the app, run `streamlit run app.py`, inspect the Overview, open Model performance after training, and submit a customer in Customer prediction. Training and app checks must be performed on your machine; no metrics or screenshots are bundled as if they had been run here.

## Deployment: Streamlit Community Cloud

Push the project to a public GitHub repository, open Streamlit Community Cloud, create an app pointing to `app.py`, and retain `requirements.txt` at the repository root. The app downloads the public dataset if it is missing. Train locally and commit `models/best_model.joblib` and `models/metrics.json` if the deployed app should show predictions and evaluation without a cloud training step (remove those model ignore rules for the deployment branch). Joblib artifacts should only be loaded from trusted sources. Alternatively, deploy without artifacts and run training in the cloud startup workflow, accounting for build time. No secrets or credentials are needed.

## Screenshots

Add genuine screenshots after running the app, for example under `screenshots/`. No screenshots are included yet.

## Key findings

Findings are computed from the downloaded data and appear in the EDA charts and dashboard. Populate this section after reviewing those plots and actual model explanations; do not interpret association as causal impact.

## Limitations and future improvements

This public dataset may not represent current customers or another operator. Cost of contact and cost of missed churn are unknown, so the 0.5 threshold and illustrative risk bands are not business-optimal. Add temporal validation, threshold/cost analysis, calibration, monitoring for drift, model explanations, and prospective retention experiments before operational use. XGBoost and SHAP are omitted from the default light dependency set to keep installation and runtime modest; a tree explanation can be added in a separately validated extension.

## GitHub description

End-to-end telco churn prediction with a leakage-safe scikit-learn pipeline, cross-validated model comparison, interpretable evaluation, reusable inference, and Streamlit dashboard.

## CV description

Built a CPU-friendly customer churn prediction application using pandas, scikit-learn pipelines, stratified cross-validation, model evaluation, and Streamlit; generated metrics and EDA outputs from IBM's public Telco dataset.
