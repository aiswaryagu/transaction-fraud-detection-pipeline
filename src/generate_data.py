"""
Synthetic Card Transaction Dataset Generator
=============================================
Generates a realistic, imbalanced transaction dataset for fraud detection.

Design principles:
- Fraud rate ~1.5% (realistic for card fraud, not 50/50 toy data)
- Fraud is NOT random noise. It follows real-world patterns so a model
  can actually learn something and produce defensible metrics:
    1. Card-not-present (online) + new device + foreign merchant + high amount
    2. Transaction velocity spikes (many txns in a short window)
    3. Large deviation from the customer's own historical spending baseline
    4. Odd-hour transactions (2am-5am) combined with other risk factors
    5. High-risk merchant categories (electronics, jewelry, gift cards, crypto)
- Legitimate transactions have natural variance too, so the classes overlap
  somewhat (as in real data) rather than being perfectly separable.

This is clearly synthetic data, generated for portfolio/demo purposes only.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

RNG_SEED = 42
rng = np.random.default_rng(RNG_SEED)

N_CUSTOMERS = 5000
N_DAYS = 90
START_DATE = datetime(2025, 1, 1)

MERCHANT_CATEGORIES = [
    "grocery", "restaurant", "gas_station", "utilities", "pharmacy",
    "clothing", "electronics", "travel", "online_marketplace",
    "jewelry", "gift_cards", "entertainment", "subscription"
]
# Baseline fraud propensity by category (before other risk factors are applied)
CATEGORY_RISK = {
    "grocery": 0.1, "restaurant": 0.1, "gas_station": 0.15, "utilities": 0.05,
    "pharmacy": 0.1, "clothing": 0.3, "electronics": 0.9, "travel": 0.5,
    "online_marketplace": 0.7, "jewelry": 1.0, "gift_cards": 1.0,
    "entertainment": 0.3, "subscription": 0.1
}

COUNTRIES = ["home"] * 90 + ["foreign_common"] * 7 + ["foreign_high_risk"] * 3


def generate_customers(n):
    """Each customer gets a spending baseline and tenure -- used to detect deviations."""
    tenure_days = rng.integers(30, 2500, size=n)
    avg_spend = np.round(rng.gamma(shape=2.0, scale=45, size=n) + 15, 2)  # ~15-300
    travel_propensity = rng.uniform(0, 1, size=n)  # some customers travel more
    return pd.DataFrame({
        "customer_id": [f"CUST{100000+i}" for i in range(n)],
        "tenure_days": tenure_days,
        "avg_spend": avg_spend,
        "travel_propensity": travel_propensity,
    })


def sample_timestamp():
    day_offset = rng.integers(0, N_DAYS)
    # Skew hour distribution to realistic daytime activity, with a small late-night tail
    hour = int(np.clip(rng.normal(14, 5), 0, 23))
    minute = rng.integers(0, 60)
    second = rng.integers(0, 60)
    return START_DATE + timedelta(days=int(day_offset), hours=hour, minutes=int(minute), seconds=int(second))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def inject_messiness(df):
    """
    Introduces realistic data-quality issues into an otherwise clean dataset,
    simulating what actually arrives from upstream payment systems.
    Only touches FEATURE columns, never is_fraud (the label stays trustworthy).
    """
    df = df.copy()
    n = len(df)

    # 1. MISSING VALUES
    # merchant_country is sometimes not captured by older POS systems
    missing_country_idx = rng.choice(n, size=int(n * 0.02), replace=False)
    df.loc[missing_country_idx, "merchant_country"] = np.nan

    # customer_tenure_days sometimes missing for new/edge-case accounts
    missing_tenure_idx = rng.choice(n, size=int(n * 0.01), replace=False)
    df.loc[missing_tenure_idx, "customer_tenure_days"] = np.nan

    # 2. INCONSISTENT FORMATTING
    # A subset of "home" country values get written inconsistently by different systems
    inconsistent_idx = rng.choice(
        df[df["merchant_country"] == "home"].index, size=int(n * 0.015), replace=False
    )
    variants = ["Home", "HOME", "home "]  # note trailing space in one variant
    df.loc[inconsistent_idx, "merchant_country"] = rng.choice(variants, size=len(inconsistent_idx))

    # 3. DUPLICATE TRANSACTIONS (payment retry / network timeout simulation)
    dup_idx = rng.choice(n, size=int(n * 0.008), replace=False)
    duplicates = df.loc[dup_idx].copy()
    df = pd.concat([df, duplicates], ignore_index=True)

    # 4. INVALID / OUT-OF-RANGE VALUES
    # Refunds mixed into the feed as negative amounts
    refund_idx = rng.choice(df.index, size=int(n * 0.006), replace=False)
    df.loc[refund_idx, "amount"] = -df.loc[refund_idx, "amount"].abs()

    return df


def generate_transactions(customers, n_transactions, target_fraud_rate=0.018):
    rows = []
    cust_idx = rng.integers(0, len(customers), size=n_transactions)

    raw_scores = np.zeros(n_transactions)

    for i in range(n_transactions):
        cust = customers.iloc[cust_idx[i]]
        ts = sample_timestamp()
        category = rng.choice(MERCHANT_CATEGORIES)

        # Country: customers with higher travel_propensity get foreign txns more often
        travel_bias = cust["travel_propensity"]
        country_probs = np.array([
            1 - 0.15 * travel_bias,   # home
            0.10 * travel_bias,       # foreign_common
            0.05 * travel_bias,       # foreign_high_risk
        ])
        country_probs = country_probs / country_probs.sum()
        country = rng.choice(["home", "foreign_common", "foreign_high_risk"], p=country_probs)

        is_online = rng.random() < (0.35 if category in ("online_marketplace", "gift_cards", "subscription") else 0.15)
        is_new_device = rng.random() < (0.08 if is_online else 0.02)

        # Amount: baseline around customer's average, with category multiplier and occasional spikes
        cat_multiplier = {"jewelry": 4.0, "electronics": 3.0, "travel": 5.0,
                           "gift_cards": 2.0, "online_marketplace": 1.5}.get(category, 1.0)
        base_amount = rng.gamma(shape=2.0, scale=cust["avg_spend"] / 2) * cat_multiplier
        amount = round(float(np.clip(base_amount, 1, 15000)), 2)

        hour = ts.hour
        is_odd_hour = hour in (1, 2, 3, 4, 5)
        deviation = amount / max(cust["avg_spend"], 1)

        # --- Fraud RISK SCORE (linear combination, converted to probability via
        # sigmoid later). Weights are deliberately strong so that combinations
        # of risk factors are genuinely learnable, mirroring how real fraud
        # detection features behave (individually weak, jointly informative). ---
        score = 0.0
        score += 2.2 * CATEGORY_RISK[category]
        score += 3.0 if country == "foreign_high_risk" else (1.0 if country == "foreign_common" else 0.0)
        score += 0.6 if is_online else 0.0
        score += 2.5 if is_new_device else 0.0
        score += 0.8 if is_odd_hour else 0.0
        score += 1.8 * np.log1p(max(deviation - 1, 0))  # only penalizes spending ABOVE baseline
        # Interaction term: new device + foreign + online is a classic account-takeover signature
        if is_new_device and country != "home" and is_online:
            score += 2.0

        raw_scores[i] = score

        rows.append({
            "transaction_id": f"TXN{i:07d}",
            "customer_id": cust["customer_id"],
            "timestamp": ts,
            "amount": amount,
            "merchant_category": category,
            "merchant_country": country,
            "is_online": int(is_online),
            "is_new_device": int(is_new_device),
            "customer_tenure_days": int(cust["tenure_days"]),
            "customer_avg_spend": round(float(cust["avg_spend"]), 2),
        })

    df = pd.DataFrame(rows)

    # Calibrate the intercept so the OVERALL fraud rate matches target_fraud_rate,
    # via bisection on the sigmoid mean -- this decouples "how separable is fraud"
    # (controlled by the weights above) from "how common is fraud" (controlled here).
    lo, hi = -20.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        rate = sigmoid(raw_scores + mid).mean()
        if rate > target_fraud_rate:
            hi = mid
        else:
            lo = mid
    intercept = (lo + hi) / 2
    fraud_prob = sigmoid(raw_scores + intercept)
    df["is_fraud"] = (rng.random(n_transactions) < fraud_prob).astype(int)

    df = df.sort_values("timestamp").reset_index(drop=True)

    # --- Velocity features: computed per customer using rolling windows over time ---
    df["txn_count_last_1h"] = 0
    df["txn_count_last_24h"] = 0
    for cust_id, grp in df.groupby("customer_id"):
        idx = grp.index
        times = grp["timestamp"].values
        counts_1h = np.zeros(len(times), dtype=int)
        counts_24h = np.zeros(len(times), dtype=int)
        for j in range(len(times)):
            t = times[j]
            counts_1h[j] = np.sum((times < t) & (times >= t - np.timedelta64(1, "h")))
            counts_24h[j] = np.sum((times < t) & (times >= t - np.timedelta64(24, "h")))
        df.loc[idx, "txn_count_last_1h"] = counts_1h
        df.loc[idx, "txn_count_last_24h"] = counts_24h

    # Inject additional velocity-driven fraud AFTER computing real velocity
    # (classic card-testing / burst-fraud pattern: several rapid small-to-medium txns)
    burst_mask = (df["txn_count_last_1h"] >= 3)
    extra_fraud_prob = np.where(burst_mask, 0.55, 0.0)
    extra_fraud = rng.random(len(df)) < extra_fraud_prob
    df["is_fraud"] = np.where(extra_fraud & (df["is_fraud"] == 0), 1, df["is_fraud"])
    
    df = inject_messiness(df)
    return df


if __name__ == "__main__":
    print("Generating customers...")
    customers = generate_customers(N_CUSTOMERS)

    print("Generating transactions (this includes rolling velocity features, may take a minute)...")
    N_TRANSACTIONS = 60000
    df = generate_transactions(customers, N_TRANSACTIONS)

    fraud_rate = df["is_fraud"].mean()
    print(f"\nGenerated {len(df):,} transactions")
    print(f"Fraud rate: {fraud_rate:.3%} ({df['is_fraud'].sum():,} fraudulent transactions)")
    print(f"\nFraud rate by merchant category:")
    print(df.groupby("merchant_category")["is_fraud"].mean().sort_values(ascending=False))
    print(f"\nFraud rate by country:")
    print(df.groupby("merchant_country")["is_fraud"].mean())

    df.to_csv("data/raw/transactions.csv", index=False)
    customers.to_csv("data/raw/customers.csv", index=False)
    print("\nSaved to data/raw/transactions.csv and data/raw/customers.csv")
