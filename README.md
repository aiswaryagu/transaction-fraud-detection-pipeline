# Transaction Risk / Fraud Detection Pipeline

A fraud detection pipeline for card transactions, built on a synthetic dataset designed to mirror
real-world fraud patterns. Focus: identify suspicious transactions while controlling false
positives, since blocking genuine customers has a real business cost.

> **Status:** data pipeline, baseline modeling, cost-aware threshold analysis, and experiment
> tracking complete. Batch scoring, containerized serving, and a dashboard are planned next. See
> Roadmap below.

## Business problem

A fintech or bank wants to flag suspicious transactions before they settle, without generating so
many false positives that legitimate customers get blocked or annoyed. Fraud is rare (roughly 1-2%
of transactions), so optimizing for accuracy alone is not meaningful: a model predicting "not
fraud" on everything would already be 98%+ accurate while catching zero fraud. The real question
is a trade-off between false positives and false negatives, evaluated at a chosen operating
threshold.

## Dataset

Synthetic card-transaction data, clearly labeled as such, with no real customer data involved.
See [`data/README.md`](data/README.md) for the full generation methodology. In short:

- 60,000 transactions, 5,000 customers, a 90-day window, roughly 1.8% fraud rate.
- Fraud probability is driven by a calibrated logistic risk score over interpretable features
  (merchant category/country, card-not-present, new device, spending-baseline deviation,
  transaction velocity), rather than pure randomness, so the label is genuinely learnable while
  still realistically imperfect to separate.
- Realistic data-quality issues (missing values, duplicates, inconsistent formatting, invalid
  amounts) are deliberately injected into the raw data, then resolved in a dedicated cleaning
  stage, documented below.

## Approach

- **Time-based train/test split** (not random). The model is trained on the first 80% of the
  period and evaluated on the last 20%, avoiding the leakage that a random split would introduce
  by letting the model see the future.
- **Class imbalance** handled via class weighting (`class_weight='balanced'` /
  `scale_pos_weight`), rather than resampling techniques that can distort real-world class ratios.
- **Primary metric: PR-AUC** (precision-recall AUC), not accuracy or ROC-AUC alone, since ROC-AUC
  can look deceptively strong on imbalanced data.
- **Secondary metric: recall at a fixed false-positive rate**, the operationally relevant
  question: at a given tolerance for flagging legitimate customers, how much fraud is actually
  caught.

## Data cleaning and feature engineering

Raw synthetic data includes deliberately injected messiness: missing values, duplicate
transactions, inconsistent categorical formatting, and invalid (negative) amounts from refunds
mixed into the feed. `src/clean_data.py` resolves each of these with printed before/after
validation stats, and `src/feature_engineering.py` then derives model-ready features (time-based
features, spend-deviation ratio, new-customer flag) as its own separate, explainable pipeline
stage.

## Results (holdout test set, 12,000 transactions)

| Model | PR-AUC | ROC-AUC | Recall @ 1% FPR | Recall @ 5% FPR |
|---|---|---|---|---|
| Logistic Regression | 0.245 | 0.914 | 30.5% | 58.3% |
| Random Forest | 0.200 | 0.900 | 20.2% | 45.3% |
| XGBoost | 0.236 | 0.899 | 25.1% | 53.4% |

A PR-AUC of roughly 0.24-0.25 against a 1.8% base rate is close to a 13x lift over random
guessing. These numbers are intentionally realistic rather than inflated: fraud detection systems
on real data commonly report PR-AUC in a similarly moderate range, since fraud and legitimate
behavior overlap in practice. Metrics were confirmed stable after the cleaning and feature
engineering stages were introduced, indicating the cleaning logic preserved signal rather than
losing or distorting it.

## Cost-aware threshold analysis

Statistical thresholds (like "1% false-positive rate") are a useful evaluation tool, but they do
not reflect actual business cost. `src/cost_analysis.py` reframes the decision threshold in terms
of GBP: a fixed investigation cost per flagged transaction versus the full transaction amount lost
if fraud goes undetected.

At the cost-optimal threshold (0.488) on the holdout set:

- 2,054 of 12,000 transactions flagged for review (about 17% of traffic)
- 185 of 223 actual fraud cases caught (roughly 83% recall at this threshold)
- Estimated savings of approximately £110,295 compared to reviewing nothing at all
- Estimated savings of approximately £792 compared to an arbitrary default threshold of 0.5

That last figure is deliberately reported as-is rather than inflated: the small gap versus a naive
threshold suggests the model's default behavior was already reasonably well-calibrated for this
specific cost structure. The value of this analysis is that the operating threshold is chosen for
a stated, defensible reason rather than an arbitrary default, and can be instantly re-optimized if
the cost assumptions change.

![Cost vs. decision threshold](docs/cost_threshold_analysis.png)

## Experiment tracking

`src/train_with_mlflow.py` trains the same three baseline models and logs each as a tracked MLflow
run (parameters, metrics, and the fitted model artifact), so results across experiments remain
permanently comparable rather than being overwritten on every run. View tracked runs locally with:

```bash
python src/train_with_mlflow.py
mlflow ui --backend-store-uri file:./mlruns
```

Then open `http://localhost:5000`.

## Architecture

```
data/                     synthetic dataset (raw, generated) + sample + generation docs
src/
  generate_data.py          synthetic transaction generator (calibrated fraud risk model)
  clean_data.py             data-quality pipeline (missing values, duplicates, formatting, refunds)
  feature_engineering.py    model-ready feature derivation, as its own pipeline stage
  train_baseline.py         model training and evaluation
  cost_analysis.py          cost-weighted threshold optimization and reporting
  train_with_mlflow.py      model training with MLflow experiment tracking
models/                    trained model artifact + metrics summaries (large artifacts gitignored)
docs/                      cost/threshold chart, architecture diagram (planned), screenshots (planned)
notebooks/                  EDA (planned)
api/                        FastAPI serving layer (planned)
tests/                      data/schema validation tests (planned)
```

## How to run

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

python src/generate_data.py
python src/clean_data.py
python src/feature_engineering.py
python src/train_baseline.py
python src/cost_analysis.py
python src/train_with_mlflow.py   # optional: adds MLflow experiment tracking
```

## Roadmap

- [x] Synthetic data generation with calibrated, interpretable fraud risk
- [x] Realistic data-quality issues, injected and resolved with a dedicated cleaning pipeline
- [x] Feature engineering as its own pipeline stage
- [x] Time-based split, class imbalance handling, baseline models (LogReg / RF / XGBoost)
- [x] PR-AUC and recall-at-fixed-FPR evaluation
- [x] Cost-weighted threshold analysis
- [x] MLflow experiment tracking
- [ ] Batch scoring script and data validation tests
- [ ] FastAPI inference endpoint and Dockerfile
- [ ] Dashboard (segment/threshold view)

## Limitations

- Data is synthetic. Real fraud data has messier, less cleanly separable patterns and additional
  feature types (network/graph signals, device fingerprinting, historical fraud rings) not modeled
  here.
- No hyperparameter tuning performed yet; these are baseline results.
- The fraud probability model, while calibrated to be realistic, encodes assumptions made about
  which factors matter. A production system would derive these from labeled historical data
  instead.
- Cost assumptions in `cost_analysis.py` (investigation cost per flag, full transaction amount as
  fraud loss) are illustrative judgment calls, not figures sourced from a real institution.

## License

MIT. See [LICENSE](LICENSE).
