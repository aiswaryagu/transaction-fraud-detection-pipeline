"""
Model Training with MLflow Experiment Tracking
=================================================
Trains the same three baseline models as train_baseline.py, but logs each
one as a tracked MLflow run: parameters, metrics, and the fitted model
itself. This makes every experiment permanently comparable, rather than
overwriting the previous run's results every time the script is executed.

Run `mlflow ui` from the project root afterward to view results in a
browser at http://localhost:5000
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier
import mlflow
import mlflow.sklearn

import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

mlflow.set_tracking_uri("file:./mlruns")

DATA_PATH = "data/processed/transactions_features.csv"
EXPERIMENT_NAME = "fraud-detection-baseline"

FEATURE_COLS_NUMERIC = [
    "amount", "is_online", "is_new_device", "customer_tenure_days",
    "customer_avg_spend", "txn_count_last_1h", "txn_count_last_24h",
    "hour_of_day", "day_of_week", "is_odd_hour", "amount_to_avg_ratio",
    "is_new_customer", "is_refund"
]
FEATURE_COLS_CATEGORICAL = ["merchant_category", "merchant_country"]


def load_features(path):
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def recall_at_fixed_fpr(y_true, y_scores, target_fpr=0.01):
    thresholds = np.unique(y_scores)
    y_true = np.asarray(y_true)
    best_recall = 0.0
    n_neg = (y_true == 0).sum()
    n_pos = (y_true == 1).sum()
    for t in sorted(thresholds, reverse=True):
        preds = (y_scores >= t).astype(int)
        fp = ((preds == 1) & (y_true == 0)).sum()
        fpr = fp / n_neg if n_neg > 0 else 0
        if fpr <= target_fpr:
            tp = ((preds == 1) & (y_true == 1)).sum()
            recall = tp / n_pos if n_pos > 0 else 0
            best_recall = max(best_recall, recall)
        else:
            break
    return best_recall


def build_preprocessor():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), FEATURE_COLS_CATEGORICAL),
        ("num", StandardScaler(), FEATURE_COLS_NUMERIC),
    ])


def main():
    print("Loading data...")
    df = load_features(DATA_PATH)

    X = df[FEATURE_COLS_NUMERIC + FEATURE_COLS_CATEGORICAL]
    y = df["is_fraud"]

    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    # Each entry: model name, the model itself, and a plain dict of the
    # hyperparameters to make visible in MLflow's comparison table.

    model_configs = [
        (
            "logistic_regression",
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42),
            {"class_weight": "balanced", "max_iter": 2000},
        ),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=400, max_depth=12, min_samples_leaf=3,
                class_weight="balanced_subsample", random_state=42, n_jobs=-1
            ),
            {"n_estimators": 400, "max_depth": 12, "min_samples_leaf": 3},
        ),
        (
            "xgboost",
            XGBClassifier(
                n_estimators=400, max_depth=5, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight, eval_metric="aucpr",
                random_state=42, n_jobs=-1
            ),
            {"n_estimators": 400, "max_depth": 5, "learning_rate": 0.05, "scale_pos_weight": round(scale_pos_weight, 2)},
        ),
    ]

    mlflow.set_experiment(EXPERIMENT_NAME)

    for name, model, params in model_configs:
        with mlflow.start_run(run_name=name):
            pipe = Pipeline([("prep", build_preprocessor()), ("clf", model)])
            pipe.fit(X_train, y_train)
            y_scores = pipe.predict_proba(X_test)[:, 1]

            pr_auc = average_precision_score(y_test, y_scores)
            roc_auc = roc_auc_score(y_test, y_scores)
            recall_1pct = recall_at_fixed_fpr(y_test, y_scores, target_fpr=0.01)
            recall_5pct = recall_at_fixed_fpr(y_test, y_scores, target_fpr=0.05)

            mlflow.log_param("model_type", name)
            for k, v in params.items():
                mlflow.log_param(k, v)

            mlflow.log_metric("pr_auc", pr_auc)
            mlflow.log_metric("roc_auc", roc_auc)
            mlflow.log_metric("recall_at_1pct_fpr", recall_1pct)
            mlflow.log_metric("recall_at_5pct_fpr", recall_5pct)

            mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle")

            print(f"{name}: PR-AUC={pr_auc:.4f}, ROC-AUC={roc_auc:.4f}, "
                  f"Recall@1%FPR={recall_1pct:.4f}, Recall@5%FPR={recall_5pct:.4f}")

    print(f"\nLogged {len(model_configs)} runs under experiment '{EXPERIMENT_NAME}'.")
    print("Run 'mlflow ui' from the project root, then open http://localhost:5000 to view them.")


if __name__ == "__main__":
    main()