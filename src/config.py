"""
Shared configuration
=======================
Feature column lists used consistently across train_baseline.py,
cost_analysis.py, and train_with_mlflow.py. Kept in one place so adding,
renaming, or removing a feature only needs to happen once, rather than
being repeated (and risking going out of sync) in every script that
trains or evaluates a model.
"""

FEATURE_COLS_NUMERIC = [
    "amount", "is_online", "is_new_device", "customer_tenure_days",
    "customer_avg_spend", "txn_count_last_1h", "txn_count_last_24h",
    "hour_of_day", "day_of_week", "is_odd_hour", "amount_to_avg_ratio",
    "is_new_customer", "is_refund"
]
FEATURE_COLS_CATEGORICAL = ["merchant_category", "merchant_country"]