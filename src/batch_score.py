"""
Batch Scoring
===============
Simulates a production batch-scoring job: loads a batch of transactions,
validates the batch against expected schema and value ranges BEFORE
scoring (fail loudly on bad input rather than silently producing garbage
predictions), scores every transaction with the trained model, applies
the cost-optimal decision threshold from cost_analysis.py, and reports
timing, since scoring speed is an operational concern in production.
"""

import pandas as pd
import numpy as np
import joblib
import json
import time
import os
from config import FEATURE_COLS_NUMERIC, FEATURE_COLS_CATEGORICAL

FEATURES_PATH = "data/processed/transactions_features.csv"
MODEL_PATH = "models/best_model.joblib"
COST_SUMMARY_PATH = "models/cost_analysis_summary.json"
OUTPUT_PATH = "data/processed/scored_transactions.csv"

VALID_MERCHANT_CATEGORIES = {
    "grocery", "restaurant", "gas_station", "utilities", "pharmacy",
    "clothing", "electronics", "travel", "online_marketplace",
    "jewelry", "gift_cards", "entertainment", "subscription"
}
VALID_MERCHANT_COUNTRIES = {"home", "foreign_common", "foreign_high_risk", "unknown"}


def load_batch(path):
    """Loads the batch to be scored. In this portfolio project, the batch
    is the same holdout test set used throughout the pipeline (the last
    20% of transactions, chronologically), standing in for what would,
    in production, be a new batch of incoming transactions."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    split_idx = int(len(df) * 0.8)
    return df.iloc[split_idx:].reset_index(drop=True)


def validate_batch(df):
    """Runs a series of checks against the incoming batch BEFORE scoring.
    Returns a list of issue strings, an empty list means the batch passed
    every check."""
    issues = []

    required_cols = FEATURE_COLS_NUMERIC + FEATURE_COLS_CATEGORICAL + ["transaction_id", "timestamp"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        issues.append(f"Missing required columns: {missing_cols}")
        return issues

    if df["transaction_id"].duplicated().any():
        n_dupes = df["transaction_id"].duplicated().sum()
        issues.append(f"{n_dupes} duplicate transaction_id(s) found in batch")

    null_counts = df[required_cols].isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0]
    if len(cols_with_nulls) > 0:
        issues.append(f"Null values found in columns that should be fully populated: {dict(cols_with_nulls)}")

    if (df["amount"] < 0).any():
        n_negative = (df["amount"] < 0).sum()
        issues.append(f"{n_negative} negative amount(s) found (refunds should already be flagged via is_refund, not negative)")

    unexpected_categories = set(df["merchant_category"].unique()) - VALID_MERCHANT_CATEGORIES
    if unexpected_categories:
        issues.append(f"Unexpected merchant_category values: {unexpected_categories}")

    unexpected_countries = set(df["merchant_country"].unique()) - VALID_MERCHANT_COUNTRIES
    if unexpected_countries:
        issues.append(f"Unexpected merchant_country values: {unexpected_countries}")

    return issues


def main():
    print("Loading model, cost-optimal threshold, and batch to score...")
    pipe = joblib.load(MODEL_PATH)
    with open(COST_SUMMARY_PATH) as f:
        cost_summary = json.load(f)
    threshold = cost_summary["optimal_threshold"]

    batch_df = load_batch(FEATURES_PATH)
    print(f"Batch size: {len(batch_df):,} transactions")

    print("\nValidating batch...")
    issues = validate_batch(batch_df)
    if issues:
        print("VALIDATION FAILED. Refusing to score this batch. Issues found:")
        for issue in issues:
            print(f"  - {issue}")
        return
    print("Validation passed: no issues found.")

    X_batch = batch_df[FEATURE_COLS_NUMERIC + FEATURE_COLS_CATEGORICAL]

    print(f"\nScoring batch (threshold = {threshold:.4f})...")
    start_time = time.perf_counter()
    fraud_scores = pipe.predict_proba(X_batch)[:, 1]
    elapsed = time.perf_counter() - start_time

    flagged = (fraud_scores >= threshold).astype(int)

    results = batch_df[["transaction_id", "timestamp", "amount"]].copy()
    results["fraud_probability"] = fraud_scores
    results["flagged_for_review"] = flagged

    os.makedirs("data/processed", exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    n_flagged = flagged.sum()
    txns_per_second = len(batch_df) / elapsed if elapsed > 0 else float("inf")

    print(f"\n{'='*60}")
    print("BATCH SCORING COMPLETE")
    print(f"{'='*60}")
    print(f"Transactions scored:     {len(batch_df):,}")
    print(f"Flagged for review:      {n_flagged:,} ({n_flagged / len(batch_df):.1%})")
    print(f"Scoring time:            {elapsed:.3f} seconds")
    print(f"Throughput:              {txns_per_second:,.0f} transactions/second")
    print(f"Results saved to:        {OUTPUT_PATH}")


if __name__ == "__main__":
    main()