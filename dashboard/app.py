"""
Fraud Detection Dashboard
===========================
An interactive dashboard for exploring the trade-off between fraud
detection thresholds and business cost. Lets a non-technical stakeholder
(fraud ops manager, reviewer) adjust the decision threshold and see the
resulting impact live, rather than reading a single static report.

Run with:
    streamlit run dashboard/app.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from config import FEATURE_COLS_NUMERIC, FEATURE_COLS_CATEGORICAL

FEATURES_PATH = "data/processed/transactions_features.csv"
MODEL_PATH = "models/best_model.joblib"


@st.cache_data
def load_test_data():
    """Loads the holdout test set and scores it once, cached so it is not
    recomputed on every slider interaction (Streamlit reruns the whole
    script top-to-bottom on every widget change, so caching expensive
    steps like model scoring is essential for responsiveness)."""
    df = pd.read_csv(FEATURES_PATH, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    split_idx = int(len(df) * 0.8)
    test_df = df.iloc[split_idx:].reset_index(drop=True)

    pipe = joblib.load(MODEL_PATH)
    X_test = test_df[FEATURE_COLS_NUMERIC + FEATURE_COLS_CATEGORICAL]
    test_df["fraud_probability"] = pipe.predict_proba(X_test)[:, 1]
    return test_df


def compute_metrics_at_threshold(df, threshold, investigation_cost_per_flag):
    """Core business logic, deliberately kept as a plain function with no
    Streamlit calls inside it, so it can be tested independently of the
    UI layer."""
    preds = (df["fraud_probability"] >= threshold).astype(int)
    y_true = df["is_fraud"].values

    n_flagged = int(preds.sum())
    tp = int(((preds == 1) & (y_true == 1)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())

    investigation_cost = n_flagged * investigation_cost_per_flag
    missed_fraud_cost = df.loc[(preds == 0) & (y_true == 1), "amount"].sum()
    total_cost = investigation_cost + missed_fraud_cost

    total_fraud = tp + fn
    recall = tp / total_fraud if total_fraud > 0 else 0.0

    return {
        "n_flagged": n_flagged,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "recall": recall,
        "investigation_cost": investigation_cost,
        "missed_fraud_cost": missed_fraud_cost,
        "total_cost": total_cost,
    }


def build_cost_curve(df, investigation_cost_per_flag, n_points=100):
    """Recomputes the full cost-vs-threshold curve for the current
    investigation cost setting -- this is what makes the chart genuinely
    interactive rather than a static image."""
    thresholds = np.linspace(0.01, 0.99, n_points)
    rows = []
    for t in thresholds:
        m = compute_metrics_at_threshold(df, t, investigation_cost_per_flag)
        rows.append({"threshold": t, **m})
    return pd.DataFrame(rows)


def main():
    st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")
    st.title("Fraud Detection: Threshold & Cost Explorer")
    st.caption(
        "Synthetic card-transaction data. Adjust the threshold and investigation "
        "cost below to see the effect on cost and fraud caught, live."
    )

    df = load_test_data()

    with st.sidebar:
        st.header("Controls")
        threshold = st.slider("Decision threshold", 0.01, 0.99, 0.49, 0.01)
        investigation_cost = st.number_input(
            "Investigation cost per flagged transaction (GBP)", min_value=0.5, value=5.0, step=0.5
        )

    metrics = compute_metrics_at_threshold(df, threshold, investigation_cost)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Transactions flagged", f"{metrics['n_flagged']:,}")
    col2.metric("Fraud caught (recall)", f"{metrics['recall']:.1%}")
    col3.metric("Total cost", f"£{metrics['total_cost']:,.2f}")
    col4.metric("False positives", f"{metrics['false_positives']:,}")

    st.subheader("Cost vs. decision threshold")
    cost_curve = build_cost_curve(df, investigation_cost)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cost_curve["threshold"], y=cost_curve["total_cost"], name="Total cost"))
    fig.add_trace(go.Scatter(x=cost_curve["threshold"], y=cost_curve["investigation_cost"], name="Investigation cost", line=dict(dash="dash")))
    fig.add_trace(go.Scatter(x=cost_curve["threshold"], y=cost_curve["missed_fraud_cost"], name="Missed fraud cost", line=dict(dash="dash")))
    fig.add_vline(x=threshold, line_dash="dot", line_color="red", annotation_text="Current threshold")
    fig.update_layout(xaxis_title="Decision threshold", yaxis_title="Cost (GBP)", height=450)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Fraud rate by merchant category")
    category_rates = df.groupby("merchant_category")["is_fraud"].mean().sort_values(ascending=False)
    st.bar_chart(category_rates)

    st.subheader("Flagged transactions (current threshold)")
    flagged_df = df[df["fraud_probability"] >= threshold].sort_values("fraud_probability", ascending=False)
    st.dataframe(
        flagged_df[["transaction_id", "timestamp", "amount", "merchant_category", "merchant_country", "fraud_probability", "is_fraud"]],
        use_container_width=True,
    )


if __name__ == "__main__":
    main()