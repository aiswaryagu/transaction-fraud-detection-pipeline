"""
Baseline Fraud Detection Model
===============================
Loads the synthetic transaction dataset, engineers features, and trains
baseline classifiers for fraud detection.

Key design decisions:
- TIME-BASED train/test split (not random) to avoid leakage -- in production
  no training on future transactions to predict the past.
- Class imbalance handled via class_weight='balanced' (not naive accuracy).
- Primary metric is PR-AUC (precision-recall AUC), not ROC-AUC or accuracy,
  because fraud is rare (~2%) and accuracy would be misleadingly high even
  for a model that predicts "not fraud" every time.
- Also report recall at a fixed false-positive rate, since in fraud ops the
  real question is: "if we can only tolerate X% of legitimate customers
  being flagged, how much fraud do we actually catch?"
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_recall_curve,
    classification_report, confusion_matrix
)
from xgboost import XGBClassifier
from config import FEATURE_COLS_NUMERIC, FEATURE_COLS_CATEGORICAL
from datetime import datetime, timezone
import joblib
import os
import json

DATA_PATH = "data/processed/transactions_features.csv"
MODEL_DIR = "models"


def load_features(path):
    # Load the cleaned, feature-engineered dataset.
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def recall_at_fixed_fpr(y_true, y_scores, target_fpr=0.01):
    # Find the best recall achievable while keeping the false-positive
    # rate at or below target_fpr -- reflects the operational limit on
    # how many legitimate customers can be flagged.
    thresholds = np.unique(y_scores)
    y_true = np.asarray(y_true)
    best_recall = 0.0
    best_threshold = None
    n_neg = (y_true == 0).sum()
    n_pos = (y_true == 1).sum()

    # Sort thresholds descending, walk down until FPR exceeds target
    for t in sorted(thresholds, reverse=True):
        preds = (y_scores >= t).astype(int)
        fp = ((preds == 1) & (y_true == 0)).sum()
        fpr = fp / n_neg if n_neg > 0 else 0
        if fpr <= target_fpr:
            tp = ((preds == 1) & (y_true == 1)).sum()
            recall = tp / n_pos if n_pos > 0 else 0
            if recall > best_recall:
                best_recall = recall
                best_threshold = t
        else:
            break
    return best_recall, best_threshold


def main():
    print("Loading cleaned, feature-engineered data...")
    df = load_features(DATA_PATH)

    feature_cols_numeric = FEATURE_COLS_NUMERIC
    feature_cols_categorical = FEATURE_COLS_CATEGORICAL

    X = df[feature_cols_numeric + feature_cols_categorical]
    y = df["is_fraud"]

    # --- TIME-BASED SPLIT: train on first 80% of the period, test on last 20% ---
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    print(f"Train: {len(X_train):,} rows ({y_train.mean():.2%} fraud) | "
          f"Test: {len(X_test):,} rows ({y_test.mean():.2%} fraud)")

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), feature_cols_categorical),
        ("num", StandardScaler(), feature_cols_numeric),
    ])

    # Fraud is a small minority of transactions (~2%). Weight the positive
    # class higher so the model does not default to predicting "not fraud"
    # for everything.
    scale_pos_weight = (y.iloc[:split_idx] == 0).sum() / max((y.iloc[:split_idx] == 1).sum(), 1)

    models = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400, max_depth=12, min_samples_leaf=3,
            class_weight="balanced_subsample", random_state=42, n_jobs=-1
        ),
        "xgboost": XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight, eval_metric="aucpr",
            random_state=42, n_jobs=-1
        ),
    }

    results = {}
    for name, model in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", model)])
        pipe.fit(X_train, y_train)
        y_scores = pipe.predict_proba(X_test)[:, 1]

        pr_auc = average_precision_score(y_test, y_scores)
        roc_auc = roc_auc_score(y_test, y_scores)
        recall_1pct, thresh = recall_at_fixed_fpr(y_test, y_scores, target_fpr=0.01)
        recall_5pct, thresh5 = recall_at_fixed_fpr(y_test, y_scores, target_fpr=0.05)

        results[name] = {
            "pr_auc": pr_auc, "roc_auc": roc_auc,
            "recall_at_1pct_fpr": recall_1pct, "recall_at_5pct_fpr": recall_5pct,
            "pipeline": pipe,
        }

        print(f"\n{'='*60}\n{name}\n{'='*60}")
        print(f"PR-AUC (primary metric):        {pr_auc:.4f}")
        print(f"ROC-AUC:                        {roc_auc:.4f}")
        print(f"Recall @ 1% FPR (threshold={thresh}): {recall_1pct:.4f}" if thresh is not None else f"Recall @ 1% FPR: {recall_1pct:.4f}")
        print(f"Recall @ 5% FPR (threshold={thresh5}): {recall_5pct:.4f}" if thresh5 is not None else f"Recall @ 5% FPR: {recall_5pct:.4f}")

    best_name = max(results, key=lambda k: results[k]["pr_auc"])
    print(f"\n{'='*60}\nBest model by PR-AUC: {best_name}\n{'='*60}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(results[best_name]["pipeline"], f"{MODEL_DIR}/best_model.joblib")
    print(f"Saved best model to {MODEL_DIR}/best_model.joblib")

    # Save a metrics summary for the README, tagged with a model_version
    # so cost_analysis.py and the API can detect if they ever fall out of
    # sync with a retrained model.
    model_version = datetime.now(timezone.utc).isoformat()
    summary = {k: {m: v for m, v in vals.items() if m != "pipeline"} for k, vals in results.items()}
    metrics_output = {
        "model_version": model_version,
        "best_model": best_name,
        "results": summary,
    }

    with open(f"{MODEL_DIR}/metrics_summary.json", "w") as f:
        json.dump(metrics_output, f, indent=2)
    print(f"Saved metrics summary to {MODEL_DIR}/metrics_summary.json")
    print(f"Model version: {model_version}")


if __name__ == "__main__":
    main()
