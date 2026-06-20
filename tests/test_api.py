"""
tests/test_api.py
Run: pytest tests/ -v
"""
import json
import pytest
from fastapi.testclient import TestClient
from app.db.database import init_db
from app.main import app

@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import app.db.database as db_mod
    db_mod.DB_PATH = str(tmp_path_factory.mktemp("db") / "test.db")
    init_db()
    with TestClient(app) as c:
        yield c

HIGH_RISK = dict(age=55, systolic_bp=155, diastolic_bp=95, bs=18.5, body_temp=102.5, heart_rate=88, village="Raipur", asha_id="ASHA-01")
LOW_RISK  = dict(age=22, systolic_bp=90,  diastolic_bp=60, bs=7.5,  body_temp=98.6,  heart_rate=70, village="Deoli",  asha_id="ASHA-02")
MID_RISK  = dict(age=35, systolic_bp=130, diastolic_bp=84, bs=10.5, body_temp=100.8, heart_rate=82)

class TestHealth:
    def test_health_check(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_frontend_loads(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "GiriSwasth" in r.text
        assert "submitTriage" in r.text

class TestTriage:
    def test_high_risk_prediction(self, client):
        r = client.post("/api/triage", json=HIGH_RISK)
        assert r.status_code == 200
        d = r.json()
        assert d["risk_level"] == "high risk"
        assert d["color"] == "red"
        assert d["urgency"] == 3
        assert d["confidence"] > 0.7
        assert len(d["flags"]) >= 1
        assert len(d["contributions"]) == 6

    def test_low_risk_prediction(self, client):
        r = client.post("/api/triage", json=LOW_RISK)
        assert r.status_code == 200
        d = r.json()
        assert d["risk_level"] == "low risk"
        assert d["color"] == "green"
        assert d["urgency"] == 1

    def test_probabilities_sum_to_one(self, client):
        r = client.post("/api/triage", json=MID_RISK)
        d = r.json()
        total = sum(d["probabilities"].values())
        assert abs(total - 1.0) < 0.01

    def test_nl_explanation_present(self, client):
        r = client.post("/api/triage", json=HIGH_RISK)
        d = r.json()
        assert "explanation" in d
        assert len(d["explanation"]) > 20

    def test_contributions_sorted_by_magnitude(self, client):
        r = client.post("/api/triage", json=HIGH_RISK)
        contribs = r.json()["contributions"]
        vals = [c["contribution"] for c in contribs]
        assert vals == sorted(vals, reverse=True)

    def test_invalid_bp_rejected(self, client):
        bad = {**HIGH_RISK, "systolic_bp": 60, "diastolic_bp": 90}
        r = client.post("/api/triage", json=bad)
        assert r.status_code == 422

    def test_out_of_range_age_rejected(self, client):
        bad = {**LOW_RISK, "age": 5}
        r = client.post("/api/triage", json=bad)
        assert r.status_code == 422

    def test_record_persisted(self, client):
        r1 = client.post("/api/triage", json=LOW_RISK)
        record_id = r1.json()["id"]
        r2 = client.get(f"/api/records/{record_id}")
        assert r2.status_code == 200
        assert r2.json()["village"] == "Deoli"

class TestDashboard:
    def test_dashboard_counts(self, client):
        r = client.get("/api/dashboard")
        assert r.status_code == 200
        d = r.json()
        assert "total" in d
        assert d["total"] >= 0
        assert "high_risk" in d and "low_risk" in d and "mid_risk" in d

    def test_model_info(self, client):
        r = client.get("/api/model-info")
        assert r.status_code == 200
        d = r.json()
        assert d["f1_weighted"] > 0.70
        assert len(d["feature_importances"]) == 6
        assert "training_notes" in d


class TestPDFAndFilters:
    def test_pdf_download(self, client):
        r1 = client.post("/api/triage", json=LOW_RISK)
        record_id = r1.json()["id"]
        r2 = client.get(f"/api/records/{record_id}/pdf")
        assert r2.status_code == 200
        assert r2.headers["content-type"] == "application/pdf"
        assert r2.content[:4] == b"%PDF"
        assert "attachment" in r2.headers["content-disposition"]

    def test_pdf_404_for_missing_record(self, client):
        r = client.get("/api/records/999999/pdf")
        assert r.status_code == 404

    def test_flagged_only_filter(self, client):
        client.post("/api/triage", json=HIGH_RISK)
        client.post("/api/triage", json=LOW_RISK)
        r = client.get("/api/records?flagged_only=true")
        assert r.status_code == 200
        records = r.json()
        assert all(rec["flagged"] for rec in records)

