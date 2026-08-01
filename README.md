# Transaction Risk / Fraud Detection Pipeline

This project implements an end-to-end fraud detection pipeline for card transactions using synthetic 
data designed to reflect realistic fraud patterns. It aims to identify suspicious transactions while 
controlling false positives, as incorrectly flagging genuine customers also carries a business cost.

> **Status:** Version 1 complete, covering data generation, cleaning, feature engineering,
> modelling, cost-aware evaluation, experiment tracking, batch scoring, real-time serving,
> containerisation, and an interactive dashboard. Planned methodological and production
> improvements are listed under Limitations.

## Business problem

A fintech or bank wants to flag suspicious transactions before they settle, without generating so
many false positives that legitimate customers get blocked or annoyed. Fraud is rare (roughly 1-2%
of transactions), so optimising for accuracy alone is not meaningful: a model predicting "not
fraud" on everything would already be 98%+ accurate while catching zero fraud. The real question
is a trade-off between false positives and false negatives, evaluated at a chosen operating
threshold.

## Dataset

Synthetic card-transaction data, clearly labelled as such, with no real customer data involved.
See [`data/README.md`](data/README.md) for the full generation methodology. In short:

- 60,000 transactions, 5,000 customers, a 90-day window, roughly 1.8% fraud rate.
- Fraud labels are generated using a calibrated logistic risk score based on interpretable features 
  such as merchant category, country, card-not-present activity, new-device use, spending deviation, 
  and transaction velocity. Randomness is retained so that fraudulent and legitimate transactions are 
  not perfectly separable.
- Realistic data-quality issues (missing values, duplicates, inconsistent formatting, invalid
  amounts) are deliberately injected into the raw data, then resolved in a dedicated cleaning
  stage.

## Approach

- **Time-based train/test split** (not random). The model is trained on the first 80% of the
  period and evaluated on the last 20%, avoiding the leakage that a random split would introduce
  by letting the model see the future.
- **Class imbalance** handled via class weighting (`class_weight='balanced'` /
  `scale_pos_weight`), rather than resampling techniques that can distort real-world class ratios.
- **Primary metric: PR-AUC** (precision-recall AUC), not accuracy or ROC-AUC alone, since ROC-AUC
  can look deceptively strong on imbalanced data.
- **Secondary metric: recall at a fixed false-positive rate**, the operationally relevant
  question: at a given tolerance for flagging legitimate customers, what proportion of fraud is
  actually caught.

## Data cleaning and feature engineering

Raw synthetic data includes deliberately injected messiness: missing values, duplicate
transactions, inconsistent categorical formatting, and invalid (negative) amounts from refunds
mixed into the feed. `src/clean_data.py` resolves each of these with printed before/after
validation stats, and `src/feature_engineering.py` then derives model-ready features (time-based
features, spend-deviation ratio, new-customer flag) as its own separate, explainable pipeline
stage.

## Results (chronological evaluation set, 12,000 transactions)

| Model | PR-AUC | ROC-AUC | Recall @ 1% FPR | Recall @ 5% FPR |
|---|---|---|---|---|
| Logistic Regression | 0.245 | 0.914 | 30.5% | 58.3% |
| Random Forest | 0.200 | 0.900 | 20.2% | 45.3% |
| XGBoost | 0.236 | 0.899 | 25.1% | 53.4% |

A PR-AUC of roughly 0.24-0.25 against a 1.8% base rate is close to a 13x lift over random
guessing. These numbers are intentionally realistic rather than inflated: the synthetic generation 
process preserves substantial overlap between fraudulent and legitimate behaviour, making the 
classification problem deliberately imperfect. Metrics were confirmed stable after the cleaning 
and feature engineering stages were introduced, indicating the cleaning logic preserved signal 
rather than losing or distorting it.

## Cost-aware threshold analysis

Statistical thresholds (like "1% false-positive rate") are a useful evaluation tool, but they do
not reflect actual business cost. `src/cost_analysis.py` reframes the decision threshold in terms
of GBP: a fixed investigation cost per flagged transaction versus the full transaction amount lost
if fraud goes undetected.

At the cost-optimal threshold (0.488) on the evaluation set:

- 2,054 of 12,000 transactions flagged for review (about 17% of traffic)
- 185 of 223 actual fraud cases caught (roughly 83% recall at this threshold)
- Estimated savings of approximately £110,295 compared to reviewing nothing at all
- Estimated savings of approximately £792 compared to an arbitrary default threshold of 0.5

That last figure is deliberately reported as-is rather than inflated: the small gap versus a naive 
threshold suggests that the default threshold of 0.5 already performed reasonably well under this 
specific cost structure. The value of this analysis is that the operating threshold is chosen for
a stated, defensible reason rather than an arbitrary default, and can be instantly re-optimised if
the cost assumptions change.

![Cost vs. decision threshold](docs/cost_threshold_analysis.png)

## Experiment tracking

`src/train_with_mlflow.py` trains the same three baseline models and logs each as a tracked MLflow
run (parameters, metrics, and the fitted model artefact), so results across experiments remain
permanently comparable rather than being overwritten on every run. View tracked runs locally with:

```bash
python src/train_with_mlflow.py
mlflow ui --backend-store-uri file:./mlruns
```

Then open `http://localhost:5000`.

## Batch scoring and data validation

`src/batch_score.py` simulates a production batch-scoring job: it validates an incoming batch of
transactions against expected schema and value ranges before scoring (refusing to score a batch
that fails validation, rather than silently producing unreliable predictions), applies the
cost-optimal threshold, and reports throughput. In a local test, it scored the 12,000-transaction 
evaluation set in under one second. Exact throughput will vary depending on the hardware and system 
load.

`tests/test_data_validation.py` is a separate, complementary check: an automated pytest suite (12
tests) confirming the cleaned and feature-engineered datasets meet baseline quality guarantees
(no missing values, no duplicates, standardised categories, realistic fraud rate). These are
regression tests, run any time the pipeline code changes, to catch a quality regression before it
silently degrades model performance. Run with:

```bash
pytest tests/test_data_validation.py -v
```

## Real-time scoring API

`api/main.py` is a FastAPI service exposing a `/score` endpoint for real-time, per-transaction
scoring, the complement to batch scoring: instead of processing many transactions on a schedule,
it scores exactly one transaction the moment it's asked to. Input is validated automatically via
Pydantic (invalid amounts, unknown categories, and out-of-range values are rejected before
reaching the model). The API refuses to start if the model and cost-optimal threshold come from 
different training runs. I verified this safeguard using both matching and mismatched version 
identifiers.

Run locally:

```bash
uvicorn api.main:app --reload
```

Then visit `http://localhost:8000/docs` for interactive API documentation.

## Containerised deployment

A `Dockerfile` packages the API into a self-contained image, so it runs identically on any machine
with Docker installed. Package versions in `requirements-api.txt` are pinned to match the exact
training environment (not loose ranges), since scikit-learn's own guidance warns that a model
pickled with one library version may not load correctly with another. Generate the model and
cost-analysis files before building the Docker image, as large generated artefacts are not
committed to the repository.

```bash
docker build -t fraud-detection-api .
docker run -p 8000:8000 fraud-detection-api
```

## Interactive dashboard

`dashboard/app.py` is a Streamlit dashboard for exploring the threshold/cost trade-off visually: an
adjustable threshold slider and investigation-cost input recompute the cost curve, flagged
transaction count, and recall live, alongside a fraud-rate-by-merchant-category breakdown and a
drill-down table of currently flagged transactions.

```bash
streamlit run dashboard/app.py
```

![Dashboard overview](docs/dashboard_overview.png)

![Dashboard detail: category breakdown and flagged transactions](docs/dashboard_detail.png)

## Architecture

```
data/                       synthetic dataset (raw, generated) + sample + generation docs
src/
  config.py                  shared feature column definitions, used across all scripts
  generate_data.py           synthetic transaction generator (calibrated fraud risk model)
  clean_data.py               data-quality pipeline (missing values, duplicates, formatting, refunds)
  feature_engineering.py      model-ready feature derivation, as its own pipeline stage
  train_baseline.py            model training and evaluation
  cost_analysis.py             cost-weighted threshold optimisation and reporting
  train_with_mlflow.py         model training with MLflow experiment tracking
  batch_score.py                batch scoring with pre-scoring data validation
api/
  main.py                      FastAPI real-time scoring service
dashboard/
  app.py                        Streamlit interactive threshold/cost explorer
models/                     trained model artefact + metrics/cost summaries (large artefacts gitignored)
docs/                        cost/threshold chart, architecture notes
notebooks/                   EDA (optional, not required for the pipeline to run)
tests/
  test_data_validation.py      automated data-quality regression tests
Dockerfile                  container definition for the real-time scoring API
requirements-api.txt         minimal pinned dependencies for the containerised API
requirements.txt              full development dependencies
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
python src/batch_score.py
pytest tests/test_data_validation.py -v
uvicorn api.main:app --reload     # real-time API, separate terminal
streamlit run dashboard/app.py    # interactive dashboard, separate terminal
```

## Roadmap

- [x] Synthetic data generation with calibrated, interpretable fraud risk
- [x] Realistic data-quality issues, injected and resolved with a dedicated cleaning pipeline
- [x] Feature engineering as its own pipeline stage
- [x] Time-based split, class imbalance handling, baseline models (LogReg / RF / XGBoost)
- [x] PR-AUC and recall-at-fixed-FPR evaluation
- [x] Cost-weighted threshold analysis
- [x] MLflow experiment tracking
- [x] Batch scoring script and automated data validation tests
- [x] FastAPI real-time inference endpoint
- [x] Dockerised deployment, with pinned dependencies and a model/threshold version safeguard
- [x] Interactive Streamlit dashboard

## Limitations

- Data is synthetic. Real fraud data has messier, less cleanly separable patterns and additional
  feature types (network/graph signals, device fingerprinting, historical fraud rings) not modelled
  here.
- No hyperparameter tuning was performed; these are baseline results.
- The fraud probability model, while calibrated to be realistic, encodes assumptions made about
  which factors matter. A production system would derive these from labelled historical data
  instead.
- Cost assumptions in `cost_analysis.py` (investigation cost per flag, full transaction amount as
  fraud loss) are illustrative judgement calls, not figures sourced from a real institution.
- The current version uses the final chronological 20% split for model evaluation, cost-based
  threshold selection, and dashboard exploration. This means it is not a completely untouched
  final test set: threshold selection is informed by the same data used to report results. A
  future version would introduce separate chronological training, validation, and test sets so
  that threshold selection does not influence final test results.
- The batch and real-time scoring paths both read from the same local model artefact; a production
  deployment would typically use a model registry rather than a file on disk.

## Licence

MIT. See [LICENSE](LICENSE).
