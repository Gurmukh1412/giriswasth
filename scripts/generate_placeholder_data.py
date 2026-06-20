"""
PLACEHOLDER DATA GENERATOR — read this before training on the output.

This sandbox cannot reach kaggle.com or archive.ics.uci.edu (network is
allowlisted to package registries only). This script generates a synthetic
dataset with the IDENTICAL SCHEMA to the real public "Maternal Health Risk
Data Set" (Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate, RiskLevel),
with clinically sensible relationships (higher age/BP/blood sugar -> higher
risk) so the full pipeline (EDA -> preprocessing -> training -> API) can be
built and tested end-to-end right now.

TO SWAP IN THE REAL DATASET (do this before your final submission):
1. Go to Kaggle and search "Maternal Health Risk Data Set" (also on the UCI
   ML Repository under the same name).
2. Download the CSV.
3. Upload it to this chat, or replace app/data/maternal_health_risk.csv
   directly in your own environment with the same column names.
4. Re-run scripts/explore_data.py and app/model/train.py — nothing else
   needs to change, since both read from this same CSV path/schema.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 900

age = rng.integers(13, 70, n).astype(float)
systolic = rng.integers(70, 160, n).astype(float)
diastolic = rng.integers(49, 100, n).astype(float)
bs = rng.uniform(6.0, 19.0, n).round(1)            # blood sugar (mmol/L)
body_temp = rng.uniform(98.0, 103.0, n).round(1)   # Fahrenheit
heart_rate = rng.integers(60, 95, n).astype(float)

# Composite risk score from normalized clinical factors + noise
score = (
    0.28 * (age - 13) / (70 - 13)
    + 0.30 * (systolic - 70) / (160 - 70)
    + 0.22 * (bs - 6.0) / (19.0 - 6.0)
    + 0.12 * (body_temp - 98.0) / (103.0 - 98.0)
    + 0.08 * (heart_rate - 60) / (95 - 60)
    + rng.normal(0, 0.07, n)
)

low_cut, high_cut = np.quantile(score, [0.40, 0.75])
risk = np.where(score <= low_cut, "low risk",
        np.where(score <= high_cut, "mid risk", "high risk"))

df = pd.DataFrame({
    "Age": age.astype(int),
    "SystolicBP": systolic.astype(int),
    "DiastolicBP": diastolic.astype(int),
    "BS": bs,
    "BodyTemp": body_temp,
    "HeartRate": heart_rate.astype(int),
    "RiskLevel": risk,
})

df.to_csv("app/data/maternal_health_risk.csv", index=False)
print(f"Wrote {len(df)} rows -> app/data/maternal_health_risk.csv")
print(df["RiskLevel"].value_counts())
