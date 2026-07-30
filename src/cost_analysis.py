"""
Cost-Weighted Threshold Analysis
==================================
Reframes model evaluation in terms of actual business cost, not just
statistical metrics like FPR. Answers the real operational question:
at what threshold does flagging transactions minimise total cost?

Cost assumptions (documented explicitly, since these are judgment calls,
not universal constants):
- Missing a fraudulent transaction (false negative) costs the full
  transaction amount, the money is simply lost.
- Investigating a flagged transaction (whether truly fraud or a false
  alarm) costs a fixed amount per flag, reflecting analyst/support time
  and customer friction. This is a FIXED cost, not a percentage of the
  transaction amount, because review effort does not scale with
  transaction size, a £10 flagged transaction and a £5,000 flagged
  transaction take roughly the same time to investigate.
"""

import pandas as pd
import numpy as np
import joblib
import json
import os
import matplotlib.pyplot as plt
from config import FEATURE_COLS_NUMERIC, FEATURE_COLS_CATEGORICAL

FEATURES_PATH = "data/processed/transactions_features.csv"
MODEL_PATH = "models/best_model.joblib"
DOCS_DIR = "docs"
MODEL_DIR = "models"

INVESTIGATION_COST_PER_FLAG = 5.0   # GBP per flagged transaction reviewed


def load_test_split(path):
    """Recreate the exact same time-based split used in train_baseline.py,
    so cost analysis is evaluated on the same holdout set the reported
    metrics came from."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    split_idx = int(len(df) * 0.8)
    return df.iloc[split_idx:].reset_index(drop=True)


def compute_cost_curve(y_true, y_scores, amounts, thresholds):
    """For every candidate threshold, compute total cost if we flag
    everything with score >= threshold."""
    results = []
    for t in thresholds:
        preds = (y_scores >= t).astype(int)

        n_flagged = preds.sum()
        investigation_cost = n_flagged * INVESTIGATION_COST_PER_FLAG

        missed_fraud_mask = (preds == 0) & (y_true == 1)
        missed_fraud_cost = amounts[missed_fraud_mask].sum()

        total_cost = investigation_cost + missed_fraud_cost

        tp = ((preds == 1) & (y_true == 1)).sum()
        fp = ((preds == 1) & (y_true == 0)).sum()
        fn = ((preds == 0) & (y_true == 1)).sum()
        tn = ((preds == 0) & (y_true == 0)).sum()

        results.append({
            "threshold": float(t),
            "n_flagged": int(n_flagged),
            "investigation_cost": float(investigation_cost),
            "missed_fraud_cost": float(missed_fraud_cost),
            "total_cost": float(total_cost),
            "true_positives": int(tp),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_negatives": int(tn),
        })
    return pd.DataFrame(results)


def main():
    print("Loading model and test data...")
    pipe = joblib.load(MODEL_PATH)
    test_df = load_test_split(FEATURES_PATH)

    feature_cols_numeric = FEATURE_COLS_NUMERIC
    feature_cols_categorical = FEATURE_COLS_CATEGORICAL
    X_test = test_df[feature_cols_numeric + feature_cols_categorical]
    y_test = test_df["is_fraud"].values
    amounts = test_df["amount"].values

    y_scores = pipe.predict_proba(X_test)[:, 1]

    thresholds = np.linspace(0.01, 0.99, 200)
    cost_df = compute_cost_curve(y_test, y_scores, amounts, thresholds)

    best_row = cost_df.loc[cost_df["total_cost"].idxmin()]

    naive_row = cost_df.iloc[(cost_df["threshold"] - 0.5).abs().argmin()]
    flag_nothing_cost = amounts[y_test == 1].sum()

    print(f"\n{'='*60}")
    print("COST-OPTIMAL THRESHOLD")
    print(f"{'='*60}")
    print(f"Threshold:            {best_row['threshold']:.4f}")
    print(f"Transactions flagged: {int(best_row['n_flagged']):,} / {len(test_df):,}")
    print(f"True positives:       {int(best_row['true_positives'])}")
    print(f"False positives:      {int(best_row['false_positives'])}")
    print(f"False negatives:      {int(best_row['false_negatives'])}")
    print(f"Investigation cost:   £{best_row['investigation_cost']:,.2f}")
    print(f"Missed fraud cost:    £{best_row['missed_fraud_cost']:,.2f}")
    print(f"TOTAL COST:           £{best_row['total_cost']:,.2f}")

    print(f"\n{'='*60}")
    print("COMPARISON")
    print(f"{'='*60}")
    print(f"Cost at naive 0.5 threshold: £{naive_row['total_cost']:,.2f}")
    print(f"Cost if we flag NOTHING (all fraud lost): £{flag_nothing_cost:,.2f}")
    savings_vs_nothing = flag_nothing_cost - best_row['total_cost']
    savings_vs_naive = naive_row['total_cost'] - best_row['total_cost']
    print(f"Savings vs. flagging nothing: £{savings_vs_nothing:,.2f}")
    print(f"Savings vs. naive 0.5 threshold: £{savings_vs_naive:,.2f}")

    os.makedirs(DOCS_DIR, exist_ok=True)
    plt.figure(figsize=(9, 5))
    plt.plot(cost_df["threshold"], cost_df["total_cost"], label="Total cost")
    plt.plot(cost_df["threshold"], cost_df["investigation_cost"], label="Investigation cost", linestyle="--")
    plt.plot(cost_df["threshold"], cost_df["missed_fraud_cost"], label="Missed fraud cost", linestyle="--")
    plt.axvline(best_row["threshold"], color="red", linestyle=":", label=f"Optimal threshold ({best_row['threshold']:.3f})")
    plt.xlabel("Decision threshold")
    plt.ylabel("Cost (GBP)")
    plt.title("Cost vs. decision threshold (test set, GBP)")
    plt.legend()
    plt.tight_layout()
    plot_path = f"{DOCS_DIR}/cost_threshold_analysis.png"
    plt.savefig(plot_path, dpi=120)
    print(f"\nSaved chart to {plot_path}")

    os.makedirs(MODEL_DIR, exist_ok=True)

    with open(f"{MODEL_DIR}/metrics_summary.json") as f:
        training_summary = json.load(f)
    model_version = training_summary["model_version"]

    summary = {
        "model_version": model_version,
        "investigation_cost_per_flag": INVESTIGATION_COST_PER_FLAG,
        "optimal_threshold": float(best_row["threshold"]),
        "optimal_total_cost": float(best_row["total_cost"]),
        "naive_threshold_total_cost": float(naive_row["total_cost"]),
        "flag_nothing_cost": float(flag_nothing_cost),
        "savings_vs_flag_nothing": float(savings_vs_nothing),
        "savings_vs_naive_threshold": float(savings_vs_naive),
        "true_positives": int(best_row["true_positives"]),
        "false_positives": int(best_row["false_positives"]),
        "false_negatives": int(best_row["false_negatives"]),
    }
    with open(f"{MODEL_DIR}/cost_analysis_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved cost analysis summary to {MODEL_DIR}/cost_analysis_summary.json")
    print(f"Model version: {model_version}")

if __name__ == "__main__":
    main()