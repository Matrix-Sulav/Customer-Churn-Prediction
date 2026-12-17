"""Leakage-safe model comparison and artifact creation."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
TARGET = "Churn"


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                                                       ("scale", StandardScaler())]), numeric),
                              ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                                         ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical)])


def candidate_models(seed: int = 42) -> dict:
    """Compact CPU models with imbalance-aware class weights."""
    return {
        "Logistic Regression": (LogisticRegression(max_iter=1500, class_weight="balanced", random_state=seed),
                                {"model__C": [0.1, 1.0, 5.0]}),
        "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=seed),
                          {"model__max_depth": [3, 6, None], "model__min_samples_leaf": [10, 30]}),
        "Random Forest": (RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample",
                                                   n_jobs=-1, random_state=seed),
                          {"model__max_depth": [8, None], "model__min_samples_leaf": [2, 8]})}


def train(data: pd.DataFrame, output_dir: str | Path = ROOT / "models", seed: int = 42) -> dict:
    """Tune on training folds, pick by CV ROC-AUC, then evaluate test once."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    X, y = data.drop(columns=TARGET), data[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rows, searches = [], {}
    for name, (estimator, grid) in candidate_models(seed).items():
        pipe = Pipeline([("preprocess", build_preprocessor(X_train)), ("model", estimator)])
        scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
                   "f1": "f1", "roc_auc": "roc_auc"}
        search = GridSearchCV(pipe, grid, scoring=scoring, refit="roc_auc", cv=cv, n_jobs=-1)
        search.fit(X_train, y_train)
        searches[name] = search
        cv_scores = {metric: float(search.cv_results_[f"mean_test_{metric}"][search.best_index_])
                     for metric in scoring}
        rows.append({"model": name, "cv_scores": cv_scores, "best_params": search.best_params_})
    # ROC-AUC reflects ranking quality; the business can later tune the decision threshold.
    winner = max(searches, key=lambda name: searches[name].best_score_)
    fitted = searches[winner].best_estimator_
    probabilities = fitted.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {"accuracy": accuracy_score(y_test, predictions),
               "precision": precision_score(y_test, predictions, zero_division=0),
               "recall": recall_score(y_test, predictions, zero_division=0),
               "f1": f1_score(y_test, predictions, zero_division=0),
               "roc_auc": roc_auc_score(y_test, probabilities),
               "confusion_matrix": confusion_matrix(y_test, predictions).tolist()}
    importance = permutation_importance(fitted, X_test, y_test, scoring="roc_auc",
                                        n_repeats=5, random_state=seed, n_jobs=-1)
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    prec, rec, _ = precision_recall_curve(y_test, probabilities)
    report = {"selected_model": winner, "selection_metric": "mean 5-fold training ROC-AUC",
              "cv_results": rows, "test_metrics": metrics,
              "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
              "pr_curve": {"precision": prec.tolist(), "recall": rec.tolist()},
              "permutation_importance": sorted(
                  [{"feature": str(name), "importance_mean": float(mean), "importance_std": float(std)}
                   for name, mean, std in zip(X.columns, importance.importances_mean, importance.importances_std)],
                  key=lambda row: row["importance_mean"], reverse=True),
              "feature_names": X.columns.tolist(), "test_size": len(X_test)}
    joblib.dump(fitted, output_dir / "best_model.joblib")
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
