"""
scripts/fetch_real_dataset.py

Pulls the REAL Maternal Health Risk dataset directly from the UCI ML
Repository (dataset id=863) via the official `ucimlrepo` package, and
replaces the synthetic placeholder at app/data/maternal_health_risk.csv.

Source: Ahmed, M. (2020). Maternal Health Risk [Dataset]. UCI Machine
Learning Repository. https://doi.org/10.24432/C5DP5D
License: CC BY 4.0 — free to use, credit the source above in your README.

Run once, then retrain:
    pip install ucimlrepo
    python scripts/fetch_real_dataset.py
    python scripts/train_model.py
"""
import pandas as pd
from ucimlrepo import fetch_ucirepo

print("Fetching dataset id=863 from UCI ML Repository...")
maternal_health_risk = fetch_ucirepo(id=863)

X = maternal_health_risk.data.features
y = maternal_health_risk.data.targets

df = pd.concat([X, y], axis=1)

# Sanity checks before overwriting anything
expected_cols = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate", "RiskLevel"]
missing = [c for c in expected_cols if c not in df.columns]
if missing:
    raise SystemExit(f"Unexpected schema — missing columns: {missing}. Got: {list(df.columns)}")

df = df[expected_cols]  # enforce exact column order our pipeline expects

print(f"\nShape: {df.shape}")
print(f"Missing values: {df.isna().sum().sum()}")
print(f"\nRiskLevel unique values (CHECK THESE MATCH 'low risk' / 'mid risk' / 'high risk'):")
print(df["RiskLevel"].unique())
print(f"\nRiskLevel counts:")
print(df["RiskLevel"].value_counts())

df.to_csv("app/data/maternal_health_risk.csv", index=False)
print("\n✓ Saved real dataset to app/data/maternal_health_risk.csv")
print("  Now run: python scripts/train_model.py")
