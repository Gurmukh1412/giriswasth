# GiriSwasth — Scope

**Core domain (build this fully):** Maternal health risk triage. An ASHA worker enters
a patient's vitals (age, systolic/diastolic BP, blood sugar, body temperature, heart rate)
into a mobile-friendly form. A trained logistic regression model classifies risk as
low / mid / high, and high-risk cases are flagged with a referral suggestion and a
plain-language "why flagged" explanation.

**Explicitly out of scope for the working prototype:** anemia risk, hypertension risk,
and any other health domain. These are only *narrated* as roadmap/scalability items in
the demo and README — the same architecture (vitals in → scaled features → classifier →
risk + explanation) generalizes to them, but we are not building them now.

**Why this scope:** one fully working, well-tested risk domain beats three half-built
ones against every line of the rubric except Innovation, and that gap is closed for free
by explaining the generalization in the pitch.
