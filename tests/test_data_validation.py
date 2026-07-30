"""
Data Validation Tests
========================
Automated checks confirming the cleaned and feature-engineered datasets
meet baseline quality guarantees. Run with:

    pytest tests/test_data_validation.py -v

These are regression tests: they exist to catch a broken pipeline (e.g.
a future change to clean_data.py or feature_engineering.py that
accidentally reintroduces nulls, or breaks the fraud rate) before it
silently degrades model quality.
"""

import pandas as pd
import pytest

CLEAN_PATH = "data/processed/transactions_clean.csv"
FEATURES_PATH = "data/processed/transactions_features.csv"

EXPECTED_MERCHANT_COUNTRIES = {
    "home",
    "foreign_common",
    "foreign_high_risk",
    "unknown",
}


@pytest.fixture(scope="module")
def clean_df():
    return pd.read_csv(CLEAN_PATH)


@pytest.fixture(scope="module")
def features_df():
    return pd.read_csv(FEATURES_PATH, parse_dates=["timestamp"])


# --- Tests on the cleaned dataset (output of clean_data.py) ---

def test_no_missing_values_in_key_columns(clean_df):
    # Clean_data.py should have filled every missing value in these columns.
    key_cols = ["merchant_country", "customer_tenure_days"]
    for col in key_cols:
        assert clean_df[col].isnull().sum() == 0, f"{col} still has missing values after cleaning"


def test_no_duplicate_transaction_ids(clean_df):
    assert clean_df["transaction_id"].duplicated().sum() == 0, "Duplicate transaction_ids remain after cleaning"


def test_no_negative_amounts(clean_df):
    # Refunds should be flagged via is_refund, not left as negative amounts.
    assert (clean_df["amount"] < 0).sum() == 0, "Negative amounts remain after cleaning"
 

def test_merchant_country_values_are_standardized(clean_df):
    # Formatting variants (Home/HOME/'home ') should have collapsed into
    # a single consistent set of values.
    actual = set(clean_df["merchant_country"].unique())
    unexpected = actual - EXPECTED_MERCHANT_COUNTRIES
    assert not unexpected, f"Unexpected merchant_country values found: {unexpected}"


def test_all_expected_countries_are_represented(clean_df):
    """Guards against a generator change silently stopping production of
    one of the expected merchant_country categories entirely."""
    actual = set(clean_df["merchant_country"].unique())
    missing = EXPECTED_MERCHANT_COUNTRIES - actual
    assert not missing, f"Expected categories missing from data: {missing}"
    

def test_is_refund_column_exists_and_is_binary(clean_df):
    assert "is_refund" in clean_df.columns
    assert set(clean_df["is_refund"].unique()).issubset({0, 1})


# --- Tests on the feature-engineered dataset (output of feature_engineering.py) ---

def test_engineered_columns_present(features_df):
    expected_new_cols = ["hour_of_day", "day_of_week", "is_odd_hour", "amount_to_avg_ratio", "is_new_customer"]
    for col in expected_new_cols:
        assert col in features_df.columns, f"Expected engineered column '{col}' is missing"


def test_hour_of_day_within_valid_range(features_df):
    assert features_df["hour_of_day"].between(0, 23).all(), "hour_of_day contains values outside 0-23"


def test_day_of_week_within_valid_range(features_df):
    assert features_df["day_of_week"].between(0, 6).all(), "day_of_week contains values outside 0-6"


def test_binary_flags_are_actually_binary(features_df):
    binary_cols = ["is_odd_hour", "is_new_customer", "is_online", "is_new_device", "is_refund"]
    for col in binary_cols:
        values = set(features_df[col].unique())
        assert values.issubset({0, 1}), f"{col} contains non-binary values: {values}"


def test_amount_to_avg_ratio_is_non_negative(features_df):
    assert (features_df["amount_to_avg_ratio"] >= 0).all(), "amount_to_avg_ratio contains negative values"


# --- Tests on the overall dataset shape and fraud rate ---

def test_fraud_rate_within_expected_range(features_df):
    """The fraud rate was calibrated to ~1.8% at generation time. This
    test guards against a future change to generate_data.py silently
    producing an unrealistic fraud rate (e.g. 0.01% or 50%)."""
    fraud_rate = features_df["is_fraud"].mean()
    assert 0.005 <= fraud_rate <= 0.05, f"Fraud rate {fraud_rate:.4f} is outside the expected realistic range"


def test_no_unexpected_row_count_change(features_df):
    """Sanity check: the pipeline should produce roughly 60,000 rows
    (60,000 generated, +0.8% duplicates injected, -duplicates removed
    during cleaning nets back to ~60,000)."""
    assert 55_000 <= len(features_df) <= 65_000, f"Unexpected row count: {len(features_df):,}"