# Predictive Customer Churn Analysis

An end-to-end machine-learning portfolio project that estimates customer churn risk and explains factors associated with cancellation.

> **Portfolio/demo note:** This repository uses a generated synthetic customer dataset. It contains no employer or customer data. Metrics produced by running the project are demonstration results, not claims about historical business performance.

## Objectives
- Generate a reproducible customer dataset with behavioral, contract, and service features.
- Explore churn patterns and build a leakage-conscious preprocessing pipeline.
- Compare Logistic Regression, Random Forest, and HistGradientBoosting.
- Evaluate ROC-AUC, precision, recall, F1, and confusion matrices.
- Export a fitted pipeline and permutation feature importance.

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.run
```

Outputs are written to `artifacts/` and generated input data to `data/`.

## Repository structure
```text
.
├── artifacts/       # metrics, plots, fitted pipeline (generated)
├── data/            # synthetic CSV (generated)
├── src/
│   ├── data.py      # synthetic data generation
│   ├── modeling.py  # preprocessing, training, evaluation
│   └── run.py       # end-to-end entry point
├── tests/
├── requirements.txt
└── README.md
```

## Methodology
1. Simulate tenure, monthly charges, support interactions, late payments, contract type, internet service, and billing preferences.
2. Split the data into stratified training and holdout sets.
3. Impute and scale numeric features; impute and one-hot encode categorical features.
4. Compare three classifiers using the same holdout set.
5. Select the model with the highest holdout ROC-AUC, then report classification metrics and permutation importance.

## Data dictionary

| Feature | Meaning |
|---|---|
| tenure_months | Customer tenure |
| monthly_charges | Monthly bill amount |
| support_tickets | Support-ticket count |
| late_payments | Recent late-payment count |
| contract_type | Monthly, annual, or two-year |
| internet_service | Fiber, DSL, or none |
| autopay | Automatic payment enabled |
| paperless_billing | Paperless billing enabled |
| churn | Synthetic binary target |

## Responsible use
A churn score is a prioritization signal, not a definitive statement about a customer. Before real deployment, validate on representative and appropriately governed data, assess subgroup performance and calibration, and establish human review for consequential actions.

## Testing
```bash
pytest -q
```

## Future improvements
- Replace the synthetic generator with a documented real dataset.
- Add temporal validation and probability calibration.
- Tune intervention thresholds using an explicit retention-cost matrix.
- Add monitoring for drift and model performance decay.


## Interactive dashboard

Install the project dependencies, then start the local dashboard:

```bash
streamlit run app.py
```

The dashboard generates synthetic customer records, compares the existing model pipeline, and shows holdout metrics. All figures remain illustrative.
