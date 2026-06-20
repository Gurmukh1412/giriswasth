"""
app/ml/predictor.py — Phase 5
SMOTE-trained tuned LR · per-patient feature contributions · NL explanation sentence.
"""

import os, json
import numpy as np
import joblib

_BASE      = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MODEL_DIR = os.path.join(_BASE, "models")

_model    = joblib.load(os.path.join(_MODEL_DIR, "model.pkl"))
_scaler   = joblib.load(os.path.join(_MODEL_DIR, "scaler.pkl"))
_le       = joblib.load(os.path.join(_MODEL_DIR, "label_encoder.pkl"))
_feat_imp = joblib.load(os.path.join(_MODEL_DIR, "feature_importances.pkl"))

with open(os.path.join(_MODEL_DIR, "metrics.json")) as f:
    _metrics = json.load(f)

FEATURES = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]

FEATURE_LABELS = {
    "Age":        "Age",
    "SystolicBP": "Systolic BP",
    "DiastolicBP":"Diastolic BP",
    "BS":         "Blood Sugar",
    "BodyTemp":   "Body Temp",
    "HeartRate":  "Heart Rate",
}

# Clinical normal ranges for NL explanation
_NORMAL_RANGES = {
    "Age":        (18, 35,  "years"),
    "SystolicBP": (90, 120, "mmHg"),
    "DiastolicBP":(60, 80,  "mmHg"),
    "BS":         (4,  7.8, "mmol/L"),
    "BodyTemp":   (97, 99,  "°F"),
    "HeartRate":  (60, 90,  "bpm"),
}

_RISK_META = {
    "low risk":  {"color":"green","action":"Routine follow-up in 4 weeks.","urgency":1},
    "mid risk":  {"color":"amber","action":"Schedule clinical review within 48 hours. Monitor BP and blood sugar.","urgency":2},
    "high risk": {"color":"red",  "action":"Immediate referral to facility. Do not delay transport.","urgency":3},
}


def predict_risk(age, systolic_bp, diastolic_bp, bs, body_temp, heart_rate) -> dict:
    vals  = [age, systolic_bp, diastolic_bp, bs, body_temp, heart_rate]
    x_raw = np.array([vals])
    x_sc  = _scaler.transform(x_raw)

    pred_idx   = _model.predict(x_sc)[0]
    proba      = _model.predict_proba(x_sc)[0]
    risk_level = _le.inverse_transform([pred_idx])[0]
    confidence = float(proba.max())

    proba_dict    = {label: round(float(p), 4) for label, p in zip(_le.classes_, proba)}
    flags         = _build_flags(age, systolic_bp, diastolic_bp, bs, body_temp, heart_rate)
    contributions = _feature_contributions(x_sc, pred_idx)
    explanation   = _build_nl_explanation(contributions, vals, risk_level)
    meta          = _RISK_META[risk_level]

    return {
        "risk_level":    risk_level,
        "confidence":    round(confidence, 4),
        "probabilities": proba_dict,
        "color":         meta["color"],
        "action":        meta["action"],
        "urgency":       meta["urgency"],
        "flags":         flags,
        "contributions": contributions,
        "explanation":   explanation,
    }


def _feature_contributions(x_sc, pred_idx) -> list[dict]:
    coef         = _model.coef_[pred_idx]
    raw_contribs = coef * x_sc[0]
    abs_vals     = np.abs(raw_contribs)
    max_abs      = abs_vals.max() if abs_vals.max() > 0 else 1.0
    norm         = (abs_vals / max_abs).tolist()

    result = []
    for i, feat in enumerate(FEATURES):
        result.append({
            "feature":      feat,
            "label":        FEATURE_LABELS[feat],
            "contribution": round(norm[i], 4),
            "direction":    "up" if raw_contribs[i] >= 0 else "down",
            "raw":          round(float(raw_contribs[i]), 4),
        })
    result.sort(key=lambda x: -x["contribution"])
    return result


def _build_nl_explanation(contributions, vals, risk_level) -> str:
    """
    Natural-language sentence explaining the top 2 drivers.
    e.g. 'Systolic BP (155 mmHg) was 29% above safe range and was the
          strongest factor. Blood sugar (18.5 mmol/L) was also elevated.'
    """
    feat_vals = dict(zip(FEATURES, vals))
    top       = [c for c in contributions if c["direction"] == "up"][:2]
    if not top:
        return "All vitals were within normal ranges — this result is low risk."

    parts = []
    for c in top:
        feat  = c["feature"]
        label = c["label"]
        val   = feat_vals[feat]
        lo, hi, unit = _NORMAL_RANGES[feat]

        if val > hi:
            pct_above = round((val - hi) / hi * 100)
            parts.append(f"{label} ({val} {unit}) was {pct_above}% above safe range")
        elif val < lo:
            pct_below = round((lo - val) / lo * 100)
            parts.append(f"{label} ({val} {unit}) was {pct_below}% below normal")
        else:
            parts.append(f"{label} ({val} {unit}) was within normal range")

    if len(parts) == 1:
        return f"{parts[0]} and was the primary driver of this {risk_level.upper()} result."
    return f"{parts[0]}, which was the primary driver. {parts[1]}."


def _build_flags(age, sbp, dbp, bs, temp, hr) -> list[str]:
    flags = []
    if sbp >= 140 or dbp >= 90:
        flags.append(f"High blood pressure ({sbp}/{dbp} mmHg) — possible hypertension")
    elif sbp >= 130 or dbp >= 85:
        flags.append(f"Elevated blood pressure ({sbp}/{dbp} mmHg) — monitor closely")
    if bs >= 11.1:
        flags.append(f"High blood sugar ({bs} mmol/L) — possible gestational diabetes")
    elif bs >= 7.8:
        flags.append(f"Borderline blood sugar ({bs} mmol/L) — needs follow-up test")
    if temp >= 102.0:
        flags.append(f"High fever ({temp}°F) — possible infection, needs urgent review")
    elif temp >= 100.4:
        flags.append(f"Low-grade fever ({temp}°F) — monitor for infection signs")
    if hr >= 90:
        flags.append(f"Elevated heart rate ({hr} bpm) — possible tachycardia")
    if age < 18:
        flags.append(f"Age {age} — adolescent pregnancy, elevated risk category")
    elif age > 35:
        flags.append(f"Age {age} — advanced maternal age, increased monitoring recommended")
    if not flags:
        flags.append("Vitals within normal ranges — routine care advised")
    return flags


def get_model_info() -> dict:
    return {
        "model_type":          _metrics["model_type"],
        "accuracy":            _metrics["accuracy"],
        "f1_weighted":         _metrics["f1_weighted"],
        "confusion_matrix":    _metrics["confusion_matrix"],
        "labels":              _metrics["labels"],
        "feature_importances": _feat_imp,
        "features":            FEATURES,
        "training_notes":      _metrics.get("training_notes", ""),
    }
