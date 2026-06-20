import pandas as pd

df = pd.read_csv("app/data/maternal_health_risk.csv")

print("Shape:", df.shape)
print("\nColumns & dtypes:")
print(df.dtypes)
print("\nMissing values per column:")
print(df.isna().sum())
print("\nClass distribution:")
print(df["RiskLevel"].value_counts())
print("\nNumeric summary:")
print(df.describe())
