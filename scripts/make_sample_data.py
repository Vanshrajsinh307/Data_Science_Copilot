"""Generate the synthetic sample datasets that ship with DataPilot.

All datasets are synthetic (randomly generated with a fixed seed), so they are
safe to share and contain no real people's data.

Usage:
    .venv\\Scripts\\python.exe scripts\\make_sample_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

OUT_DIR = Path(__file__).resolve().parents[1] / "sample_data"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def make_customer_churn(n: int = 650, seed: int = 7) -> pd.DataFrame:
    """Binary classification: which customers churn?"""
    rng = np.random.default_rng(seed)

    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.25, 0.20]
    )
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n,
        p=[0.35, 0.20, 0.25, 0.20],
    )
    tenure = rng.integers(1, 73, size=n)
    monthly = np.round(rng.normal(68, 18, size=n).clip(20, 125), 2)
    support_calls = rng.poisson(1.8, size=n).clip(0, 9)
    senior = rng.choice(["Yes", "No"], size=n, p=[0.16, 0.84])

    total = np.round(tenure * monthly * rng.uniform(0.92, 1.04, size=n), 2)
    # A few missing values, as in real billing exports.
    missing_mask = rng.random(n) < 0.04
    total = total.astype(object)
    total[missing_mask] = np.nan

    logit = (
        -2.4
        + np.where(contract == "Month-to-month", 1.35, 0.0)
        + np.where(contract == "One year", -0.25, 0.0)
        + np.where(contract == "Two year", -0.95, 0.0)
        + np.where(payment == "Electronic check", 0.55, 0.0)
        - 0.045 * (tenure - 30)
        + 0.022 * (monthly - 68)
        + 0.38 * support_calls
        + np.where(senior == "Yes", 0.45, 0.0)
        + rng.normal(0, 0.75, size=n)
    )
    churn = np.where(rng.random(n) < _sigmoid(logit), "Yes", "No")

    signup = pd.Timestamp("2021-01-01") + pd.to_timedelta(rng.integers(0, 1100, size=n), unit="D")
    return pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:04d}" for i in range(1, n + 1)],
            "signup_date": signup.strftime("%Y-%m-%d"),
            "tenure_months": tenure,
            "monthly_charges": monthly,
            "total_charges": total,
            "contract_type": contract,
            "payment_method": payment,
            "support_calls": support_calls,
            "is_senior": senior,
            "churn": churn,
        }
    )


def make_house_prices(n: int = 520, seed: int = 11) -> pd.DataFrame:
    """Regression: estimate the sale price of a house."""
    rng = np.random.default_rng(seed)

    locations = np.array(["Downtown", "Riverside", "Suburbia", "Hillview", "Lakewood"])
    location_mult = {"Downtown": 1.55, "Riverside": 1.30, "Suburbia": 1.05, "Hillview": 0.95, "Lakewood": 0.85}
    location = rng.choice(locations, size=n, p=[0.22, 0.20, 0.28, 0.15, 0.15])

    area = rng.integers(450, 4200, size=n)
    bedrooms = np.clip(np.round(area / 900 + rng.normal(0, 0.7, size=n)), 1, 6).astype(int)
    bathrooms = np.clip(np.round(bedrooms / 1.8 + rng.normal(0, 0.3, size=n)), 1, 4).astype(int)
    age = rng.integers(0, 75, size=n)
    distance = np.round(rng.uniform(1, 38, size=n), 1)
    garage = rng.choice(["Yes", "No"], size=n, p=[0.62, 0.38])
    energy = rng.choice(["A", "B", "C", "D", "E"], size=n, p=[0.12, 0.23, 0.30, 0.22, 0.13])
    energy_bonus = {"A": 14000, "B": 7000, "C": 0, "D": -6000, "E": -12000}

    price = (
        48000
        + area * 175 * np.vectorize(location_mult.get)(location)
        + bedrooms * 6500
        + bathrooms * 7000
        + np.where(garage == "Yes", 16000, 0)
        + np.vectorize(energy_bonus.get)(energy)
        - age * 650
        - distance * 1900
        + rng.normal(0, 28000, size=n)
    )
    price = np.round(price.clip(55000, None), 0)

    listing = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 700, size=n), unit="D")
    return pd.DataFrame(
        {
            "property_id": [f"PROP-{i:04d}" for i in range(1001, 1001 + n)],
            "listing_date": listing.strftime("%Y-%m-%d"),
            "location": location,
            "area_sqft": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "age_years": age,
            "distance_to_city_km": distance,
            "has_garage": garage,
            "energy_rating": energy,
            "price": price,
        }
    )


def make_iris() -> pd.DataFrame:
    """Multiclass classification: the classic iris flower dataset (150 rows)."""
    bunch = load_iris(as_frame=True)
    frame = bunch.frame.copy()
    frame.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]
    frame["species"] = frame["species"].map(dict(enumerate(bunch.target_names)))
    return frame


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = {
        "customer_churn.csv": make_customer_churn(),
        "house_prices.csv": make_house_prices(),
        "iris.csv": make_iris(),
    }
    for filename, frame in datasets.items():
        path = OUT_DIR / filename
        frame.to_csv(path, index=False)
        print(f"wrote {filename}: {frame.shape[0]} rows x {frame.shape[1]} columns")


if __name__ == "__main__":
    main()
