"""Generate the bundled sample datasets. Both are deliberately messy so the agents have something to handle.

- data/sample_dataset.csv: customer churn (classification, target "churn"):
  missing values, percentage strings and an ID column.
- data/sample_regression.csv: house prices (regression, target "price_lakhs"):
  numbers written with thousands separators, skewed prices, an ID column.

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


def make_regression_dataset(n_rows: int = 300, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    location = rng.choice(["Central", "Suburb", "Outskirts"], n_rows, p=[0.25, 0.5, 0.25])
    area = rng.integers(450, 3200, n_rows)
    bedrooms = np.clip(area // 600 + rng.integers(0, 2, n_rows), 1, 6)
    age = rng.integers(0, 40, n_rows)
    parking = rng.choice(["Yes", "No"], n_rows, p=[0.6, 0.4])

    base = {"Central": 9.5, "Suburb": 6.0, "Outskirts": 3.8}
    price = (
        np.array([base[loc] for loc in location]) * area / 100
        * (1 - 0.008 * age)
        * np.where(parking == "Yes", 1.08, 1.0)
        * rng.lognormal(0, 0.12, n_rows)
    )

    df = pd.DataFrame({
        "listing_id": [f"L{5000 + i}" for i in range(n_rows)],
        "location": location,
        "area_sqft": [f"{a:,}" for a in area],
        "bedrooms": bedrooms,
        "age_years": age.astype(float),
        "parking": parking,
        "price_lakhs": np.round(price, 2),
    })
    for col, frac in [("age_years", 0.05), ("parking", 0.03)]:
        idx = rng.choice(n_rows, int(n_rows * frac), replace=False)
        df.loc[idx, col] = np.nan
    return df


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent.parent / "data"
    data_dir.mkdir(exist_ok=True)
    for name, frame in [("sample_dataset.csv", make_dataset()), ("sample_regression.csv", make_regression_dataset())]:
        frame.to_csv(data_dir / name, index=False)
        print(f"Wrote {data_dir / name}")
