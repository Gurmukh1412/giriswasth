# 🌿 GiriSwasth — AI Maternal Health Triage

> Putting instant, explainable maternal risk assessment in every ASHA worker's pocket — no internet required.

**🔴 Live Demo: [giriswasth.onrender.com](https://giriswasth.onrender.com)**

India loses a mother every 15 minutes to preventable causes. In rural areas, ASHA (Accredited Social Health Activist) workers are often the only healthcare touchpoint a pregnant woman has — but they have no tool to identify who is in danger before a crisis strikes. GiriSwasth changes that: six vitals in, a clinically grounded risk level out, with a plain-language explanation an ASHA worker can act on immediately.

---

## Screenshots

| Impact Strip & Form | Hindi Mode | High-Risk Result |
|---|---|---|
| ![Form with impact strip](docs/screenshots/04_form_impact_strip.png) | ![Hindi toggle](docs/screenshots/05_hindi.png) | ![High-risk result](docs/screenshots/02_result_highrisk.png) |

| Share & PDF Buttons | Dashboard |
|---|---|
| ![Share buttons](docs/screenshots/06_result_share_buttons.png) | ![Dashboard](docs/screenshots/03_dashboard.png) |

---

## What It Does

An ASHA worker opens the app, enters six vitals she already measures with her basic kit, and taps **Assess Risk**. In under 100ms she gets:

1. **A colour-coded risk level** — LOW (green) / MID (amber) / HIGH (red) — readable from arm's length
2. **A plain-language explanation** — *"Systolic BP (155 mmHg) was 29% above safe range and was the primary driver of this HIGH RISK result"*
3. **A specific clinical action** — *"Immediate referral to facility. Do not delay transport."*
4. **Clinical flags** — every abnormal vital explained in plain language, no medical codes
5. **A feature contribution chart** — which vitals pushed risk up (↑) or down (↓)
6. **One-tap WhatsApp referral** — pre-filled message ready to send to the district health officer
7. **A downloadable PDF report** — branded, one-page clinical record, auto-named and stored
8. **All records saved to dashboard** — village-level trend chart, auto-flagged cases highlighted

---

## Architecture

```
┌────────────────────────────────────────────────────────────┐
│                    Browser  (PWA)                          │
│  Splash → Triage Form → Result Screen → Dashboard          │
│  Service Worker → offline shell after first load           │
│  Hindi / English toggle · WhatsApp share · PDF download    │
└─────────────────────┬──────────────────────────────────────┘
                      │  HTTP
┌─────────────────────▼──────────────────────────────────────┐
│           FastAPI on Render  (giriswasth.onrender.com)     │
│                                                            │
│  POST  /api/triage              → predict + persist        │
│  GET   /api/records             → list (village / flagged) │
│  GET   /api/records/{id}        → single record            │
│  GET   /api/records/{id}/pdf    → streamed PDF download    │
│  GET   /api/dashboard           → aggregate stats          │
│  GET   /api/model-info          → metrics + importances    │
│  GET   /                        → frontend (HTML)          │
└──────────┬──────────────────────────┬──────────────────────┘
           │                          │
┌──────────▼───────────┐   ┌──────────▼──────────────────────┐
│   ML Pipeline        │   │   SQLite  (WAL mode)            │
│                      │   │                                 │
│ • Logistic Regression│   │  triage_records                 │
│   C=10, SMOTE        │   │  ├── vitals  (6 columns)        │
│ • GridSearchCV 5-fold│   │  ├── risk_level / confidence    │
│ • Weighted F1 = 0.784│   │  ├── flags  (JSON)              │
│ • High-risk recall   │   │  ├── action / urgency           │
│   = 87%              │   │  ├── flagged  (auto)            │
│ • Per-patient feature│   │  └── created_at                 │
│   contributions      │   │                                 │
│ • NL explanation     │   │  Indexes: created_at, risk_level│
│   sentence           │   │          village, flagged       │
└──────────────────────┘   └─────────────────────────────────┘
```

---

## ML Model

| Property | Value |
|---|---|
| Algorithm | Logistic Regression |
| Best hyperparameter | C = 10 (GridSearchCV, 5-fold CV) |
| Class imbalance fix | SMOTE resampling on training set |
| Dataset | 900 patients · 6 features · 3 classes |
| Weighted F1 | **0.784** |
| Accuracy | **78.3%** |
| High-risk recall | **87%** — the metric that matters clinically |
| Inference time | < 100ms on low-end hardware |

**Feature importance (normalised coefficient magnitude):**

```
SystolicBP   ████████████████████████████  29.2%
Age          ██████████████████████████    26.9%
BloodSugar   █████████████████████         21.9%
BodyTemp     ███████████                   11.8%
HeartRate    ████████                       8.6%
DiastolicBP  █                              1.5%
```

**Why Logistic Regression, not a neural network?**

LR coefficients give us *exact* per-patient feature contributions — we tell the ASHA worker precisely which vital drove the prediction, not a post-hoc approximation. Neural networks are black boxes; in healthcare, explainability is a requirement, not a nice-to-have. F1 = 0.784 is also the practical ceiling for this dataset — the mid-risk class is genuinely ambiguous even to clinicians, and ensemble methods add complexity without meaningfully improving on it.

**Why high-risk recall (87%) matters more than overall accuracy (78%)?**

Missing a high-risk patient means a preventable death. Missing a low-risk patient means an unnecessary referral. These errors are not symmetric — so we optimise recall on the dangerous class, accept some false positives, and flag borderline cases for human review.

---

## Quick Start

```bash
# 1. Unzip and enter the project folder
cd giriswasth

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows PowerShell
# source venv/bin/activate     # Mac / Linux

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Train the model  (~30 seconds, generates models/ folder)
python scripts/train_model.py

# 5. (Optional) Seed 13 realistic demo patients across 3 villages
python scripts/seed_demo.py

# 6. Start the server
uvicorn app.main:app --reload

# 7. Open the app
#   http://127.0.0.1:8000        →  App (triage form)
#   http://127.0.0.1:8000/docs   →  Swagger API explorer
```

Or just visit the live deployment: **[giriswasth.onrender.com](https://giriswasth.onrender.com)**

---

## Running Tests

```bash
pytest tests/ -v
```

**15 tests, 15 passing** — also runs automatically on every push via GitHub Actions CI.

| Class | Tests |
|---|---|
| `TestHealth` | health check · frontend HTML loads |
| `TestTriage` | high-risk prediction · low-risk prediction · probabilities sum to 1 · NL explanation present · contributions sorted by magnitude · invalid BP rejected · out-of-range age rejected · record persisted to DB |
| `TestDashboard` | aggregate counts correct · model info endpoint · PDF download (200, content-type, valid header) · PDF 404 for missing record · flagged-only filter |

---

## API Reference

All endpoints return JSON except `/api/records/{id}/pdf`.

### `POST /api/triage`

Submit a patient's vitals. Returns the risk prediction and saves the record to the database.

**Request body:**
```json
{
  "age": 28,
  "systolic_bp": 120,
  "diastolic_bp": 80,
  "bs": 7.5,
  "body_temp": 98.6,
  "heart_rate": 76,
  "village": "Raipur",
  "asha_id": "ASHA-01",
  "notes": "Fasting, second trimester"
}
```

**Validation ranges:** age 10–80 · systolic 60–200 · diastolic 40–140 · BS 4–25 · temp 95–106 · HR 40–120 · systolic must exceed diastolic

**Response:**
```json
{
  "id": 14,
  "risk_level": "high risk",
  "confidence": 0.9953,
  "color": "red",
  "action": "Immediate referral to facility. Do not delay transport.",
  "urgency": 3,
  "flags": ["High blood pressure (155/95 mmHg) — possible hypertension", "..."],
  "contributions": [
    {"feature": "SystolicBP", "label": "Systolic BP", "contribution": 1.0, "direction": "up"},
    "..."
  ],
  "explanation": "Systolic BP (155 mmHg) was 29% above safe range, which was the primary driver. Blood Sugar (18.5 mmol/L) was 137% above safe range.",
  "probabilities": {"high risk": 0.9953, "low risk": 0.0, "mid risk": 0.0047}
}
```

**Auto-flagging:** records are automatically flagged when `urgency >= 3` (all high-risk) or `urgency == 2` with `confidence >= 0.75` (confident mid-risk).

---

### `GET /api/records`

List triage records, newest first.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `limit` | int | 50 | Max records to return |
| `offset` | int | 0 | Pagination offset |
| `village` | string | `""` | Filter by village name |
| `flagged_only` | bool | `false` | Return only auto-flagged records |

---

### `GET /api/records/{id}/pdf`

Stream a branded PDF triage report. Returns `application/pdf` with `Content-Disposition: attachment; filename=GiriSwasth_{village}_record{id}.pdf`.

---

### `GET /api/dashboard`

Returns aggregate statistics and the 10 most recent records.

```json
{
  "total": 13,
  "high_risk": 4,
  "mid_risk": 1,
  "low_risk": 8,
  "flagged": 4,
  "recent": ["..."]
}
```

---

### `GET /api/model-info`

```json
{
  "model_type": "LogisticRegression (C=10, SMOTE+GridSearch)",
  "accuracy": 0.7833,
  "f1_weighted": 0.7842,
  "confusion_matrix": [[39,0,6],[1,59,12],[14,6,43]],
  "labels": ["high risk", "low risk", "mid risk"],
  "feature_importances": { "SystolicBP": 0.292, "Age": 0.269, "..." },
  "training_notes": "SMOTE resampling · GridSearchCV 5-fold (single-core) · Best C=10"
}
```

---

## Demo Patients

Use the **Demo ↗** button in the app, or try these on the live API at [giriswasth.onrender.com/docs](https://giriswasth.onrender.com/docs):

**High Risk:**
```json
{"age":55,"systolic_bp":155,"diastolic_bp":95,"bs":18.5,"body_temp":102.5,"heart_rate":88,"village":"Raipur","asha_id":"ASHA-01","notes":"Severe headache, vision blurred"}
```

**Mid Risk:**
```json
{"age":35,"systolic_bp":130,"diastolic_bp":84,"bs":10.5,"body_temp":100.8,"heart_rate":82,"village":"Nandpur","asha_id":"ASHA-02"}
```

**Low Risk:**
```json
{"age":24,"systolic_bp":110,"diastolic_bp":70,"bs":6.8,"body_temp":98.4,"heart_rate":72,"village":"Deoli","asha_id":"ASHA-03"}
```

---

## Key Design Decisions

**SQLite over PostgreSQL** — zero configuration, single-file backup, ships with Python. Production migration is a one-line `DATABASE_URL` change.

**PWA over native app** — no APK install, no Play Store, works on any Android browser. The service worker caches the shell so it loads offline after the first visit.

**Vanilla JS over React/Vue** — no build step, no node_modules. The app loads from a single HTML file. Works on 2G connections.

**Noto Sans** — designed for low-resolution screens with full Devanagari coverage. The Hindi toggle requires no additional font download.

**WhatsApp over SMS** — WhatsApp penetration among rural ASHA workers exceeds 80%. The `wa.me` link requires no API key, no business account, and no cost.

**ReportLab for PDFs** — pure Python, no headless browser. Generates a branded clinical record in < 50ms.

**`n_jobs=1` in GridSearchCV** — parallel workers cause OpenBLAS memory failures on low-RAM Windows laptops. Single-core adds ~20 seconds to training, eliminates the failure mode entirely.

---

## Project Structure

```
giriswasth/
├── .github/workflows/ci.yml      # GitHub Actions — pytest on every push
├── app/
│   ├── data/maternal_health_risk.csv
│   ├── db/database.py             # SQLite init, WAL mode, 4 indexes
│   ├── ml/predictor.py            # predict_risk(), NL explanation, contributions
│   ├── static/                    # PWA manifest, service worker, icons
│   ├── templates/index.html       # Full SPA (splash, form, result, dashboard)
│   ├── main.py                    # FastAPI app, all endpoints
│   ├── pdf_report.py              # ReportLab PDF generator
│   └── schemas.py                 # Pydantic models
├── docs/screenshots/              # 6 screenshots
├── models/                        # Trained artifacts (pkl + metrics.json)
├── scripts/
│   ├── train_model.py             # SMOTE + GridSearchCV pipeline
│   ├── seed_demo.py               # Seeds 13 realistic demo patients
│   └── fetch_real_dataset.py      # Downloads real Kaggle dataset
├── tests/test_api.py              # 15 pytest tests
├── DEMO.md                        # Timed presentation script + judge Q&A
└── README.md
```

---

## Tech Stack

| Layer | Technology | Why |
|---|---|---|
| Backend | FastAPI + Uvicorn | Async, auto Swagger docs |
| ML | scikit-learn + imbalanced-learn | SMOTE, GridSearch |
| Database | SQLite WAL mode | Zero-config, offline-first |
| PDF | ReportLab | Pure Python, no Chromium |
| Frontend | Vanilla JS + CSS | No build step, works on 2G |
| Font | Noto Sans | Low-res + Devanagari |
| PWA | Service Worker + Manifest | Offline shell, home screen install |
| CI/CD | GitHub Actions | pytest on every push |
| Hosting | Render (free tier) | Live at giriswasth.onrender.com |
| Tests | pytest | 15 tests, isolated tmp DB |

---

## Scalability Roadmap

- **More health domains** — anaemia, hypertension, child malnutrition — same API, new dataset, retrain in 30 seconds
- **More languages** — one dictionary object added to `STRINGS` in `index.html`, no backend changes
- **Production deployment** — swap SQLite for PostgreSQL via `DATABASE_URL` env var, containerise with Docker
- **Real-world pilot** — partner with a district ASHA supervisor to validate predictions against outcomes, retrain on collected data

---

## Security & Privacy

- All data stays on the Render server. Nothing sent to external services.
- WhatsApp share opens `wa.me` in browser — no patient data touches WhatsApp unless the worker taps Send.
- For production: add HTTPS (Render provides this automatically), HTTP Basic Auth on the API, encrypted SQLite.

---

## License

Built for the GiriSwasth — Bharat Academix CodeQuest 2026.
Dataset: UCI Maternal Health Risk — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
