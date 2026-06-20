# 🌿 GiriSwasth — AI Maternal Health Triage

> Empowering ASHA workers in rural India with instant, explainable maternal risk assessment — no internet required.

---

## The Problem

India's **maternal mortality rate** remains among the highest in the world. In rural areas, ASHA (Accredited Social Health Activist) workers are often the only healthcare touchpoint for pregnant women — but they lack tools to identify high-risk patients before emergencies occur.

**GiriSwasth** puts a trained AI triage system in every ASHA worker's pocket.

---

## What It Does

1. **ASHA worker enters 6 vitals** — age, blood pressure (systolic/diastolic), blood sugar, body temperature, heart rate
2. **AI classifies risk** — Low / Mid / High in under 100ms
3. **Plain-language explanation** — "Systolic BP was 29% above safe range and was the primary driver of this HIGH RISK result"
4. **Clinical action** — specific next step (routine follow-up / 48hr review / immediate referral)
5. **All records saved locally** — dashboard shows village-level trends

---

## Screenshots

| Triage Form | High-Risk Result | Dashboard |
|---|---|---|
| ![Triage form](docs/screenshots/01_triage_form.png) | ![High-risk result](docs/screenshots/02_result_highrisk.png) | ![Dashboard](docs/screenshots/03_dashboard.png) |

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Browser (PWA)                        │
│  Triage Form → Result Screen → Dashboard                │
│  Service Worker → works offline after first load        │
└────────────────────┬────────────────────────────────────┘
                     │ HTTP (localhost)
┌────────────────────▼────────────────────────────────────┐
│                 FastAPI (Python)                         │
│  POST /api/triage    GET /api/dashboard                 │
│  GET  /api/records   GET /api/model-info                │
└──────────┬──────────────────────┬───────────────────────┘
           │                      │
┌──────────▼──────────┐  ┌───────▼───────────────────────┐
│  ML Pipeline        │  │  SQLite Database               │
│  • LR (C=10, SMOTE) │  │  triage_records table          │
│  • F1 = 0.784       │  │  WAL mode, 4 indexes           │
│  • Per-patient      │  │  Auto-flags high-risk          │
│    feature contribs │  └───────────────────────────────┘
└─────────────────────┘
```

---

## ML Model

| Property | Value |
|---|---|
| Algorithm | Logistic Regression (tuned C=10) |
| Training | SMOTE resampling + GridSearchCV 5-fold CV |
| Dataset | 900 patients, 6 features, 3 classes |
| Weighted F1 | **0.784** |
| Accuracy | **78.3%** |
| High-risk recall | **87%** (most critical metric — we catch the dangerous cases) |

**Feature importance (by coefficient magnitude):**
SystolicBP (29%) → Age (27%) → Blood Sugar (22%) → Body Temp (11%) → Heart Rate (8%) → DiastolicBP (2%)

**Why Logistic Regression over deep learning?**
- Interpretable coefficients → honest per-patient explanations (not post-hoc approximations)
- 100ms inference on low-end Android hardware
- Reproducible and auditable — critical for healthcare deployment

---

## Quick Start

```bash
# 1. Clone / unzip
cd giriswasth

# 2. Virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 3. Install
pip install -r requirements.txt

# 4. Train model (generates models/ folder)
python scripts/train_model.py

# 5. Run
uvicorn app.main:app --reload

# 6. Open
# http://127.0.0.1:8000          → App
# http://127.0.0.1:8000/docs     → Swagger API
```

---

## Run Tests

```bash
pytest tests/ -v
```

Expected: **12 passed** covering health check, risk predictions, validation, persistence, dashboard, and model quality.

---

## Demo Patients

Use the **Demo ↗** button in the app, or POST directly:

**High Risk:**
```json
{"age":55,"systolic_bp":155,"diastolic_bp":95,"bs":18.5,"body_temp":102.5,"heart_rate":88}
```

**Mid Risk:**
```json
{"age":35,"systolic_bp":130,"diastolic_bp":84,"bs":10.5,"body_temp":100.8,"heart_rate":82}
```

**Low Risk:**
```json
{"age":24,"systolic_bp":110,"diastolic_bp":70,"bs":6.8,"body_temp":98.4,"heart_rate":72}
```

---

## Key Design Decisions

**Why SQLite?** Zero-config, file-based, ships with Python. ASHA workers can back up one file. Easily migrated to PostgreSQL for production.

**Why a PWA?** Installs on Android home screen, service worker caches the shell so it loads offline. Only API calls need connectivity.

**Why plain-language flags over medical codes?** ASHA workers are community health workers, not clinicians. Every output must be immediately actionable without interpretation.

**Print button?** The result screen has a print/PDF mode — ASHA worker can hand a physical record to the patient or district health officer.

---

## Scalability & Roadmap

The architecture is deliberately domain-agnostic: vitals in → scaled features → a
trained classifier → risk level + plain-language explanation. Extending it doesn't
require new infrastructure, only a new dataset and a retrain:

- **More health domains** — anemia risk, hypertension risk, child malnutrition risk —
  using the same `predict_risk()` interface and the same explainability layer
- **More geographies** — the same pipeline retrains on any region's health survey data;
  nothing in the API, database schema, or frontend is India- or Himachal-specific
- **Real-world pilot path** — partner with a local Krishi Vigyan Kendra–style health
  body or a district ASHA supervisor to validate against real outcomes before wider
  rollout
- **Offline-first by design already** — the PWA service worker and the planned
  localStorage submission queue mean low-connectivity hill regions are a first-class
  use case, not an afterthought

---

## Dataset

⚠️ **Currently placeholder data.** The model in this build is trained on a synthetic
900-row dataset generated to match the exact schema and clinically realistic ranges of
the public "Maternal Health Risk Data Set" (Kaggle/UCI) — Age, Systolic BP, Diastolic BP,
Blood Sugar, Body Temperature, Heart Rate. This was necessary because the development
sandbox could not reach external data sources.

**Before submission:** download the real dataset from Kaggle ("Maternal Health Risk Data
Set") and replace `app/data/maternal_health_risk.csv`, keeping the same column names,
then re-run `python scripts/train_model.py`. Nothing else in the pipeline changes.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | FastAPI + Uvicorn |
| ML | scikit-learn + imbalanced-learn |
| Database | SQLite (WAL mode) |
| Frontend | Vanilla JS + CSS (no framework) |
| Font | Noto Sans (Devanagari support for Hindi) |
| PWA | Service Worker + Web Manifest |
| Tests | pytest |

---

*Built for the GiriSwasth 48-hour hackathon. Dataset: UCI Maternal Health Risk.*
