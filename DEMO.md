# GiriSwasth — Demo Script

Target: 3 minutes live, no dead air. Practice this twice before the real thing.

## Before you start

- [ ] `uvicorn app.main:app --reload` running, `http://127.0.0.1:8000` open and loaded
- [ ] Real dataset swapped in and retrained (not the placeholder) — see README → Dataset
- [ ] Phone charged, on the same WiFi, browser open to your laptop's LAN IP (test this beforehand — see "Phone access" below)
- [ ] A couple of practice records already submitted so the dashboard isn't empty when you switch to Hindi/show the impact strip

## The 3-minute flow

**0:00 – 0:20 — The problem (one breath, no slides needed)**
> "ASHA workers in hill regions do maternal health visits with no decision support — they catch problems by eye, often after it's already serious. GiriSwasth gives them a few seconds of AI-backed triage on the spot, in their own language, even offline."

**0:20 – 1:10 — Live triage (the core demo)**
1. Tap **Demo ↗** to load the high-risk patient → point out this is real, no hardcoded result
2. Tap **Assess Risk** → red screen lands, confidence %, "Why this result" plain-language explanation
3. Point at the **Key Drivers** bars — "this isn't a black box, it's the model's actual coefficients"
4. Tap **हिं** — show the whole form/result flips to Hindi instantly. *This is the moment that separates you from every other team's English-only demo.*

**1:10 – 1:40 — Real-world integration (judges remember this)**
1. Tap **Share Referral via WhatsApp** → WhatsApp opens with a pre-filled referral message
2. Say: "This is how it actually reaches a district health officer — no new app for them to install"
3. Tap **Download PDF Report** → a real branded PDF downloads, not a browser print dialog
4. Say: "ASHA worker hands this to the patient or the PHC — paper trail included"

**1:40 – 2:10 — Dashboard + impact**
1. Switch to **Dashboard** tab → stat cards, trend chart, flagged records visibly marked
2. Back on the triage form, point at the impact strip: "X assessments so far · Y flagged" → "this is designed to feel like a tool already in daily use, not a one-off demo"

**2:10 – 2:40 — Under the hood (technical credibility)**
> "Logistic regression, tuned with GridSearch and SMOTE for class balance, trained on the UCI Maternal Health Risk dataset — 1,013 real patient records from rural Bangladesh. F1 of [insert your real retrained number]. 15 automated tests, all passing. FastAPI backend, SQLite, installable as a PWA so it works offline in low-connectivity hill regions."

**2:40 – 3:00 — Scale & close**
> "The architecture is domain-agnostic — vitals in, risk + explanation out. Same pipeline extends to anemia, hypertension, child malnutrition, any health survey dataset, any state. We built one domain deep rather than three shallow, because that's what a real pilot needs first."

## If a judge asks...

- **"How is this different from existing apps?"** → Preventive + offline-first + explainable, not just another symptom checker. Built specifically for the ASHA workflow, not adapted from a generic health app.
- **"How did you validate the model?"** → 5-fold cross-validation, held-out test set, confusion matrix available on request (`/api/model-info`).
- **"What happens with bad data?"** → Pydantic validation rejects out-of-range vitals before they ever reach the model; 422 with a clear message, nothing silently wrong gets stored.
- **"What's the real-world adoption plan?"** → Partner with a district ASHA supervisor or Krishi Vigyan Kendra–style body for a pilot before wider rollout (see README → Scalability & Roadmap).

## Phone access (test this the night before, not 5 minutes before judging)

1. Find your laptop's LAN IP: `ipconfig` (Windows) → look for IPv4 Address, e.g. `192.168.1.42`
2. On your phone (same WiFi), open `http://192.168.1.42:8000`
3. If it doesn't load: check Windows Firewall isn't blocking inbound connections on port 8000, and that `uvicorn` is bound to `0.0.0.0` not `127.0.0.1` — run it as `uvicorn app.main:app --host 0.0.0.0 --reload` for this to work.

## If something breaks live

Stay calm, don't debug on stage. Say: "Let me show you that on the backup," and switch to a screen-recorded video if you have one. A 10-second pause fixing a typo kills momentum far more than smoothly moving past a glitch.
