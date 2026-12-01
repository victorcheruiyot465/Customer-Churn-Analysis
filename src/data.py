from pathlib import Path
import numpy as np
import pandas as pd


def make_churn_data(n=5000, seed=42):
    """Create a reproducible synthetic customer churn dataset."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, n)
    charges = np.clip(rng.normal(75, 22, n), 20, 150)
    tickets = rng.poisson(1.2, n)
    late = rng.poisson(0.45, n)
    contract = rng.choice(["monthly", "annual", "two_year"], n, p=[.55, .28, .17])
    internet = rng.choice(["fiber", "dsl", "none"], n, p=[.48, .37, .15])
    autopay = rng.choice(["yes", "no"], n, p=[.58, .42])
    paperless = rng.choice(["yes", "no"], n, p=[.68, .32])
    logit = (-2.0 - .035 * tenure + .018 * (charges - 70)
             + .42 * tickets + .55 * late
             + 1.05 * (contract == "monthly")
             - .55 * (contract == "two_year")
             + .45 * (internet == "fiber")
             - .5 * (autopay == "yes"))
    probability = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, probability)
    return pd.DataFrame({
        "tenure_months": tenure, "monthly_charges": charges.round(2),
        "support_tickets": tickets, "late_payments": late,
        "contract_type": contract, "internet_service": internet,
        "autopay": autopay, "paperless_billing": paperless, "churn": churn
    })


def save_data(output="data/customers.csv", n=5000, seed=42):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = make_churn_data(n=n, seed=seed)
    frame.to_csv(path, index=False)
    return frame
