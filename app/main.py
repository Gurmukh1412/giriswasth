"""
app/main.py — GiriSwasth API Phase 3
Added: static file serving + HTML frontend route
"""

import json
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, Response
from contextlib import asynccontextmanager
import os

from app.db.database import init_db, get_connection
from app.ml.predictor import predict_risk, get_model_info
from app.schemas import TriageRequest, TriageResponse, RecordOut, DashboardStats
from app.pdf_report import generate_record_pdf

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TEMPLATE = os.path.join(_BASE, "app", "templates", "index.html")
_STATIC   = os.path.join(_BASE, "app", "static")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="GiriSwasth API",
    description="Maternal health risk triage for ASHA workers",
    version="0.3.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=_STATIC), name="static")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def frontend():
    with open(_TEMPLATE, encoding="utf-8") as f:
        return f.read()


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "GiriSwasth API", "version": "0.3.0"}


@app.post("/api/triage", response_model=TriageResponse)
def triage(req: TriageRequest):
    if req.systolic_bp <= req.diastolic_bp:
        raise HTTPException(status_code=422, detail="Systolic BP must be greater than diastolic BP.")

    result = predict_risk(
        age=req.age, systolic_bp=req.systolic_bp, diastolic_bp=req.diastolic_bp,
        bs=req.bs, body_temp=req.body_temp, heart_rate=req.heart_rate,
    )
    flagged = result["urgency"] >= 3 or (result["urgency"] == 2 and result["confidence"] >= 0.75)
    flags_json = json.dumps(result["flags"])

    conn = get_connection()
    try:
        cur = conn.execute(
            """INSERT INTO triage_records
               (village,asha_id,age,systolic_bp,diastolic_bp,bs,body_temp,
                heart_rate,risk_level,confidence,urgency,flags,action,flagged,notes)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (req.village or "", req.asha_id or "", req.age, req.systolic_bp,
             req.diastolic_bp, req.bs, req.body_temp, req.heart_rate,
             result["risk_level"], result["confidence"], result["urgency"],
             flags_json, result["action"], int(flagged), req.notes or ""),
        )
        conn.commit()
        record_id = cur.lastrowid
    finally:
        conn.close()

    return TriageResponse(
        id=record_id, risk_level=result["risk_level"], confidence=result["confidence"],
        color=result["color"], action=result["action"], urgency=result["urgency"],
        flags=result["flags"], probabilities=result["probabilities"],
        contributions=result.get("contributions", []),
        explanation=result.get("explanation", ""),
    )


@app.get("/api/records", response_model=list[RecordOut])
def get_records(limit: int = 50, offset: int = 0, village: str = "", flagged_only: bool = False):
    conn = get_connection()
    try:
        clauses = []
        params: list = []
        if village:
            clauses.append("village=?")
            params.append(village)
        if flagged_only:
            clauses.append("flagged=1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([limit, offset])
        rows = conn.execute(
            f"SELECT * FROM triage_records {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
            params).fetchall()
    finally:
        conn.close()
    return [_row_to_record(r) for r in rows]


@app.get("/api/records/{record_id}", response_model=RecordOut)
def get_record(record_id: int):
    conn = get_connection()
    try:
        row = conn.execute("SELECT * FROM triage_records WHERE id=?", (record_id,)).fetchone()
    finally:
        conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="Record not found")
    return _row_to_record(row)


@app.get("/api/records/{record_id}/pdf")
def get_record_pdf(record_id: int):
    conn = get_connection()
    try:
        row = conn.execute("SELECT * FROM triage_records WHERE id=?", (record_id,)).fetchone()
    finally:
        conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="Record not found")

    record = _row_to_record(row).model_dump()
    pdf_bytes = generate_record_pdf(record)

    village_slug = (record["village"] or "patient").replace(" ", "_")
    filename = f"GiriSwasth_{village_slug}_record{record_id}.pdf"

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/dashboard", response_model=DashboardStats)
def dashboard():
    conn = get_connection()
    try:
        totals = conn.execute("""
            SELECT COUNT(*) AS total,
                   SUM(CASE WHEN risk_level='high risk' THEN 1 ELSE 0 END) AS high_risk,
                   SUM(CASE WHEN risk_level='mid risk'  THEN 1 ELSE 0 END) AS mid_risk,
                   SUM(CASE WHEN risk_level='low risk'  THEN 1 ELSE 0 END) AS low_risk,
                   SUM(flagged) AS flagged
            FROM triage_records""").fetchone()
        recent_rows = conn.execute(
            "SELECT * FROM triage_records ORDER BY created_at DESC LIMIT 10").fetchall()
    finally:
        conn.close()
    return DashboardStats(
        total=totals["total"] or 0, high_risk=totals["high_risk"] or 0,
        mid_risk=totals["mid_risk"] or 0, low_risk=totals["low_risk"] or 0,
        flagged=totals["flagged"] or 0, recent=[_row_to_record(r) for r in recent_rows],
    )


@app.get("/api/model-info")
def model_info():
    return get_model_info()


def _row_to_record(row) -> RecordOut:
    return RecordOut(
        id=row["id"], village=row["village"], asha_id=row["asha_id"],
        age=row["age"], systolic_bp=row["systolic_bp"], diastolic_bp=row["diastolic_bp"],
        bs=row["bs"], body_temp=row["body_temp"], heart_rate=row["heart_rate"],
        risk_level=row["risk_level"], confidence=row["confidence"], urgency=row["urgency"],
        flags=json.loads(row["flags"]), action=row["action"],
        flagged=bool(row["flagged"]), notes=row["notes"], created_at=row["created_at"],
    )
