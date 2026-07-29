"""
Feature Engineering
=====================
Takes the cleaned transaction data and builds model-ready features.
Kept as its own separate stage.
"""

import pandas as pd
import os

CLEAN_PATH = "data/processed/transactions_clean.csv"
FEATURES_PATH = "data/processed/transactions_features.csv"


def load_clean(path):
    return pd.read_csv(path, parse_dates=["timestamp"])


def add_time_features(df):
    # Extract hour/day-of-week patterns and flag classic high-risk odd hours (1am-5am).
    df = df.copy()
    df["hour_of_day"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_odd_hour"] = df["hour_of_day"].isin([1, 2, 3, 4, 5]).astype(int)
    return df


def add_spend_deviation_feature(df):
    # How many multiples of the customer's own average spend this transaction represents.
    df = df.copy()
    df["amount_to_avg_ratio"] = df["amount"] / df["customer_avg_spend"].clip(lower=1)
    return df


def add_customer_tenure_feature(df):
    # Flag accounts under 90 days old -- less transaction history to trust.
    df = df.copy()
    df["is_new_customer"] = (df["customer_tenure_days"] < 90).astype(int)
    return df


def engineer_features(df):
    df = add_time_features(df)
    df = add_spend_deviation_feature(df)
    df = add_customer_tenure_feature(df)
    return df


def main():
    print("Loading cleaned data...")
    df = load_clean(CLEAN_PATH)
    print(f"Loaded {len(df):,} rows")

    df = engineer_features(df)

    new_cols = ["hour_of_day", "day_of_week", "is_odd_hour", "amount_to_avg_ratio", "is_new_customer"]
    print(f"\nEngineered features added: {new_cols}")
    print(f"\nSummary of new features:")
    print(df[new_cols].describe())

    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(FEATURES_PATH, index=False)
    print(f"\nSaved feature-engineered data to {FEATURES_PATH}")


if __name__ == "__main__":
    main()