"""Generate data/sample_dataset.csv: a small, deliberately messy customer-churn table.

Messiness is intentional so the agents have something to handle:
missing values, percentage strings, a blank-heavy numeric column and an ID column.
Run: python scripts/make_sample_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

N_ROWS = 400
SEED = 42


def make_dataset(n_rows: int = N_ROWS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    contract = rng.choice(["Month-to-month", "One year", "Two year"], n_rows, p=[0.55, 0.25, 0.20])
    tenure = rng.integers(1, 72, n_rows)
    monthly = np.round(rng.normal(70, 25, n_rows).clip(18, 120), 2)
    support_calls = rng.poisson(1.5, n_rows)
    discount = rng.choice([0, 5, 10, 15, 20], n_rows)

    # Churn risk rises with short contracts, short tenure, high bills and many support calls.
    logit = (
        -1.0
        + 1.4 * (contract == "Month-to-month")
        - 0.03 * tenure
        + 0.015 * (monthly - 70)
        + 0.45 * support_calls
        - 0.04 * discount
    )
    churn = rng.random(n_rows) < 1 / (1 + np.exp(-logit))

    df = pd.DataFrame({
        "customer_id": [f"C{10000 + i}" for i in range(n_rows)],
        "gender": rng.choice(["Male", "Female"], n_rows),
        "age": rng.integers(18, 80, n_rows).astype(float),
        "tenure_months": tenure,
        "contract": contract,
        "payment_method": rng.choice(["Card", "Bank transfer", "UPI", "Cash"], n_rows),
        "monthly_charges": monthly,
        "total_charges": np.round(monthly * tenure, 2),
        "discount": [f"{d}%" for d in discount],
        "support_calls": support_calls,
        "churn": np.where(churn, "Yes", "No"),
    })

    # Inject missing values.
    for col, frac in [("age", 0.06), ("payment_method", 0.04), ("total_charges", 0.03)]:
        idx = rng.choice(n_rows, int(n_rows * frac), replace=False)
        df.loc[idx, col] = np.nan
    return df


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "sample_dataset.csv"
    out.parent.mkdir(exist_ok=True)
    make_dataset().to_csv(out, index=False)
    print(f"Wrote {out}")
