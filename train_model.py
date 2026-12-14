"""Generate a reproducible, explicitly synthetic P2P loan cohort and train ROI model."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA_DIR, MODEL_DIR = ROOT / "dataset", ROOT / "models"
FEATURES = ["grade", "dti", "employment_length"]
GRADES = np.array(list("ABCDEFG"))
RATES = dict(zip(GRADES, [0.075, 0.095, 0.125, 0.16, 0.205, 0.255, 0.31]))
DEFAULT_RISK = dict(zip(GRADES, [0.025, 0.045, 0.075, 0.12, 0.19, 0.28, 0.39]))


def generate_dataset(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    """Simulate 36-month loans and derive realized simple ROI from cash recovery.

    Synthetic defaults are more likely for weaker grades, high DTI, and short
    employment. Borrowers repay monthly until default; recovery is partial. ROI
    is (cash received - principal) / principal, expressed as percent.
    """
    rng = np.random.default_rng(seed)
    grade_idx = rng.choice(7, n, p=[.13, .20, .23, .19, .13, .08, .04])
    grade = GRADES[grade_idx]
    dti = np.clip(rng.beta(2.0, 4.2, n) * 55, 0, 55)
    employment = np.clip(np.rint(rng.exponential(5, n)), 0, 10)
    # Preserve a small realistic missingness rate; pipeline handles it.
    dti[rng.random(n) < .025] = np.nan
    employment[rng.random(n) < .035] = np.nan
    months = 36
    principal = rng.uniform(1000, 25000, n)
    apr = np.array([RATES[g] for g in grade])
    observed_dti = np.nan_to_num(dti, nan=20)
    observed_emp = np.nan_to_num(employment, nan=5)
    risk = np.array([DEFAULT_RISK[g] for g in grade])
    hazard = np.clip(risk + np.maximum(observed_dti - 20, 0) * .0018
                     - np.minimum(observed_emp, 10) * .0035, .005, .72)
    # Convert annualized default tendency into monthly conditional hazard.
    monthly_hazard = 1 - (1 - hazard) ** (1 / 3)
    roi = np.empty(n)
    for i in range(n):
        monthly_rate = apr[i] / 12
        payment = principal[i] * monthly_rate / (1 - (1 + monthly_rate) ** -months)
        default_month = next((m for m in range(1, months + 1)
                              if rng.random() < monthly_hazard[i]), None)
        paid_months = months if default_month is None else default_month - 1
        balance = principal[i]
        cash = 0.0
        for _ in range(paid_months):
            interest = balance * monthly_rate
            principal_paid = min(balance, payment - interest)
            cash += interest + principal_paid
            balance -= principal_paid
        if default_month is not None:
            # Workout recovers a grade and seasoning dependent share of balance.
            recovery_rate = np.clip(.48 - grade_idx[i] * .035
                                   + min(default_month, 18) * .006
                                   + rng.normal(0, .09), .05, .75)
            cash += balance * recovery_rate
        roi[i] = (cash - principal[i]) / principal[i] * 100
    return pd.DataFrame({"grade": grade, "dti": dti,
                         "employment_length": employment, "roi_pct": roi,
                         "principal_usd": principal, "apr_assumption": apr,
                         "default_month": [None] * n,
                         "dataset_type": "SYNTHETIC DEMONSTRATION — NOT HISTORICAL"})


def train() -> dict:
    DATA_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    df = generate_dataset()
    # The holdout is untouched until final evaluation. Preprocessing is fitted
    # within the pipeline on training rows only to avoid leakage.
    x_train, x_test, y_train, y_test = train_test_split(
        df[FEATURES], df["roi_pct"], test_size=.2, random_state=42)
    prep = ColumnTransformer([
        ("grade", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                             ("encode", OneHotEncoder(handle_unknown="ignore"))]), ["grade"]),
        ("numeric", SimpleImputer(strategy="median"), ["dti", "employment_length"]),
    ])
    model = Pipeline([("preprocess", prep), ("regressor", RandomForestRegressor(
        n_estimators=320, min_samples_leaf=4, max_features=.9,
        random_state=42, n_jobs=-1))])
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    metrics = {"r2": float(r2_score(y_test, pred)),
               "mae": float(mean_absolute_error(y_test, pred)),
               "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
               "train_rows": len(x_train), "test_rows": len(x_test),
               "total_rows": len(df), "seed": 42,
               "target_definition": "Simulated 36-month total ROI: (cash repayments + recovery - principal) / principal × 100",
               "dataset_type": "SYNTHETIC DEMONSTRATION — NOT HISTORICAL"}
    df.to_csv(DATA_DIR / "synthetic_loans.csv", index=False)
    joblib.dump(model, MODEL_DIR / "roi_model.joblib")
    holdout = x_test.copy()
    holdout["actual_roi"] = y_test
    holdout["predicted_roi"] = pred
    holdout.to_csv(MODEL_DIR / "holdout_predictions.csv", index=False)
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    train()
