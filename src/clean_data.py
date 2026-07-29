"""
Data Cleaning Pipeline
=======================
Takes the raw synthetic transaction data (which includes deliberately
injected messiness) and produces a clean, validated dataset ready for
feature engineering and modeling.

Handles:
1. Inconsistent categorical formatting (country name casing/whitespace)
2. Missing values (merchant_country, customer_tenure_days)
3. Duplicate transactions
4. Invalid values (negative amounts = refunds, flagged not discarded)

Prints before/after stats at each stage, so cleaning is measurable and
auditable, not just "trust me it's clean."
"""

import pandas as pd
import numpy as np
import os

RAW_PATH = "data/raw/transactions.csv"
CLEAN_PATH = "data/processed/transactions_clean.csv"


def load_raw(path):
    return pd.read_csv(path, parse_dates=["timestamp"])


def report(df, stage):
    print(f"\n--- {stage} ---")
    print(f"Rows: {len(df):,}")
    missing = df.isnull().sum()
    print(f"Missing values:\n{missing[missing > 0]}")
    print(f"Duplicate transaction_ids: {df['transaction_id'].duplicated().sum()}")
    print(f"Negative amounts: {(df['amount'] < 0).sum()}")
    print(f"Distinct merchant_country values: {df['merchant_country'].nunique(dropna=False)}")


def standardize_country(df):
    """Collapse formatting variants (Home / HOME / 'home ') into one consistent value."""
    df = df.copy()
    df["merchant_country"] = df["merchant_country"].astype(str).str.strip().str.lower()
    # astype(str) turns real NaN into the literal string "nan" -- convert it back
    df.loc[df["merchant_country"] == "nan", "merchant_country"] = np.nan
    return df
    

# def standardize_country(df):
    # df = df.copy()

    # df["merchant_country"] = (
        # df["merchant_country"]
        # .astype("string")         # Using .astype("string") avoids that detour entirely
        # .str.strip()
        # .str.lower()
    # )

    # return df


def handle_missing_values(df):
    df = df.copy()
    df["merchant_country"] = df["merchant_country"].fillna("unknown")
    median_tenure = df["customer_tenure_days"].median()
    df["customer_tenure_days"] = df["customer_tenure_days"].fillna(median_tenure)
    return df


def remove_duplicates(df):
    df = df.copy()
    before = len(df)
    df = df.drop_duplicates(subset="transaction_id", keep="first")
    print(f"Removed {before - len(df)} duplicate transaction(s)")
    return df


def handle_refunds(df):
    """Flag negative-amount rows as refunds; keep them, store amount as absolute value."""
    df = df.copy()
    df["is_refund"] = (df["amount"] < 0).astype(int)
    df["amount"] = df["amount"].abs()
    return df


def main():
    print("Loading raw data...")
    df = load_raw(RAW_PATH)
    report(df, "BEFORE cleaning")

    df = standardize_country(df)
    df = handle_missing_values(df)
    df = remove_duplicates(df)
    df = handle_refunds(df)

    report(df, "AFTER cleaning")

    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)
    print(f"\nSaved cleaned data to {CLEAN_PATH}")


if __name__ == "__main__":
    main()