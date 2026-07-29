# Data

This project uses a synthetic card-transaction dataset, clearly labeled as such. No real customer
or transaction data is used anywhere in this repo.

## Why synthetic

Real fraud datasets are either private (bank data) or heavily anonymized (for example,
PCA-transformed datasets that hide feature meaning). Generating synthetic data with named,
interpretable features (merchant category, country, device, velocity) makes it possible to
demonstrate full feature engineering and business reasoning, rather than fitting a model to opaque
columns.

## Files

- `sample/transactions_sample.csv`: a 2,000-row sample committed to the repo, for quick inspection
  without regenerating anything.
- `raw/`: the full dataset (60,000 transactions), not committed (see `.gitignore`). Regenerate with
  the command below.
- `processed/`: output of the cleaning and feature engineering stages, not committed (regeneratable
  from the raw data).

## Regenerating the full pipeline

```bash
python src/generate_data.py
python src/clean_data.py
python src/feature_engineering.py
```

`generate_data.py` deterministically generates 60,000 transactions across 5,000 synthetic
customers over a 90-day window (fixed random seed = 42, so results are reproducible), with a
calibrated roughly 1.8% fraud rate. Fraud probability is driven by a logistic risk score over:

- merchant category risk (jewelry, electronics, travel, and gift cards are higher-risk categories)
- merchant country (home, foreign, foreign high-risk)
- card-not-present (online) transactions
- new or unrecognized device
- odd-hour transactions (1am-5am)
- deviation from the customer's own historical spending baseline
- transaction velocity (multiple transactions within a 1-hour window, a classic card-testing
  pattern)

After the fraud label is assigned, the generator deliberately injects realistic data-quality
issues into the feature columns only (never the label): missing values in `merchant_country` and
`customer_tenure_days`, inconsistent formatting of country values, duplicate transaction records,
and negative amounts representing refunds mixed into the feed.

`clean_data.py` resolves each of these issues (standardizing formatting, filling missing values,
removing duplicates, flagging refunds with an `is_refund` column) and prints before/after
validation statistics. `feature_engineering.py` then derives model-ready features from the cleaned
data as a separate, documented stage.

See `src/generate_data.py`, `src/clean_data.py`, and `src/feature_engineering.py` for the exact
logic at each stage.
