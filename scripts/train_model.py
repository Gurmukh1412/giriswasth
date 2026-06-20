"""
Phase 5 — GiriSwasth Training Script (memory-safe version)
Single-core GridSearch, reduced grid, no parallel workers.
Run: python scripts/train_model.py
"""

import sys, os, json, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

DATA_PATH = os.path.join(os.path.dirname(__file__), "../app/data/maternal_health_risk.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "../models")
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURES = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]

# ── 1. Load + encode ───────────────────────────────────────────
df = pd.read_csv(DATA_PATH).dropna()
print(f"Dataset: {df.shape}  |  Classes: {df['RiskLevel'].value_counts().to_dict()}")

le = LabelEncoder()
le.fit(["low risk", "mid risk", "high risk"])
X = df[FEATURES].values
y = le.transform(df["RiskLevel"].values)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y)
print(f"Train: {X_train.shape[0]}  Test: {X_test.shape[0]}")

# ── 2. SMOTE ───────────────────────────────────────────────────
sm = SMOTE(random_state=42)
X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)
print(f"After SMOTE: {X_train_sm.shape[0]} samples")

# ── 3. GridSearch — single core to avoid memory issues ────────
print("\n── Tuned Logistic Regression (single-core) ──")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

lr_grid = GridSearchCV(
    LogisticRegression(max_iter=2000, random_state=42),
    {"C": [0.1, 1, 5, 10], "solver": ["lbfgs"]},
    cv=cv,
    scoring="f1_weighted",
    n_jobs=1,          # ← single core, no subprocess spawning
    verbose=1,
)
lr_grid.fit(X_train_sm, y_train_sm)
model = lr_grid.best_estimator_

pred = model.predict(X_test)
f1   = f1_score(y_test, pred, average="weighted")
acc  = accuracy_score(y_test, pred)

print(f"\nBest params: {lr_grid.best_params_}")
print(f"Test F1:     {f1:.4f}")
print(f"Accuracy:    {acc:.4f}")
print()
print(classification_report(y_test, pred, target_names=le.classes_))

cm = confusion_matrix(y_test, pred)
print("Confusion Matrix (rows=actual, cols=predicted):")
print(f"  Labels: {le.classes_.tolist()}")
print(cm)

# ── 4. Cross-val sanity check ──────────────────────────────────
cv_scores = cross_val_score(model, X_scaled, y, cv=cv, scoring="f1_weighted", n_jobs=1)
print(f"\n5-Fold CV F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ── 5. Feature importances from coefficients ──────────────────
coef_abs  = np.abs(model.coef_).mean(axis=0)
total     = coef_abs.sum()
norm_imp  = {f: round(float(v / total), 6) for f, v in zip(FEATURES, coef_abs)}
norm_imp_sorted = dict(sorted(norm_imp.items(), key=lambda x: -x[1]))

print("\nFeature Importances (normalised |coef|):")
for feat, val in norm_imp_sorted.items():
    bar = "█" * int(val * 100)
    print(f"  {feat:15s} {bar} {val:.3f}")

# ── 6. Save artifacts ──────────────────────────────────────────
joblib.dump(model,    f"{MODEL_DIR}/model.pkl")
joblib.dump(scaler,   f"{MODEL_DIR}/scaler.pkl")
joblib.dump(le,       f"{MODEL_DIR}/label_encoder.pkl")
joblib.dump(norm_imp, f"{MODEL_DIR}/feature_importances.pkl")

metrics = {
    "model_type":          f"LogisticRegression (C={lr_grid.best_params_['C']}, SMOTE+GridSearch)",
    "accuracy":            round(float(acc), 4),
    "f1_weighted":         round(float(f1), 4),
    "confusion_matrix":    cm.tolist(),
    "labels":              le.classes_.tolist(),
    "feature_importances": norm_imp,
    "features":            FEATURES,
    "training_notes":      f"SMOTE resampling · GridSearchCV 5-fold (single-core) · Best C={lr_grid.best_params_['C']}",
}
with open(f"{MODEL_DIR}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(f"\n✓ Artifacts saved to {MODEL_DIR}/")

# ── 7. Hand-test ───────────────────────────────────────────────
print("\n── Hand-test ──")
patients = [
    ("Low-risk",   [22, 90,  60, 7.5,  98.6, 70]),
    ("High-risk",  [55, 155, 95, 18.5, 102.5, 88]),
    ("Borderline", [35, 120, 78, 12.0, 100.2, 76]),
]
for label, vals in patients:
    x_sc  = scaler.transform([vals])
    pred_i = model.predict(x_sc)[0]
    proba = model.predict_proba(x_sc)[0]
    risk  = le.inverse_transform([pred_i])[0]
    conf  = max(proba) * 100
    print(f"  {label:12s} → {risk} ({conf:.1f}% confidence)")

print("\nPhase 5 training complete ✓")
