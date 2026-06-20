"""
app/pdf_report.py
Generates a branded one-page clinical PDF for a single triage record,
using ReportLab. Returns raw PDF bytes — no temp files on disk.
"""
from io import BytesIO
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas

TEAL = HexColor("#0D4F4F")
WARM_WHITE = HexColor("#F9F7F4")
SLATE = HexColor("#2C3E50")
RISK_COLORS = {
    "high risk": HexColor("#C0392B"),
    "mid risk": HexColor("#E67E22"),
    "low risk": HexColor("#27AE60"),
}


def generate_record_pdf(record: dict) -> bytes:
    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    w, h = A4
    margin = 18 * mm
    y = h

    # ── Header ──
    c.setFillColor(TEAL)
    c.rect(0, h - 32 * mm, w, 32 * mm, fill=1, stroke=0)
    c.setFillColor(HexColor("#FFFFFF"))
    c.setFont("Helvetica-Bold", 20)
    c.drawString(margin, h - 14 * mm, "GiriSwasth")
    c.setFont("Helvetica", 10)
    c.drawString(margin, h - 21 * mm, "Maternal Health Risk Assessment")
    c.setFont("Helvetica", 8)
    c.drawRightString(w - margin, h - 14 * mm, f"Record #{record['id']}")
    c.drawRightString(w - margin, h - 19 * mm, record["created_at"])
    y = h - 32 * mm

    # ── Risk banner ──
    risk = record["risk_level"]
    band_h = 22 * mm
    c.setFillColor(RISK_COLORS.get(risk, SLATE))
    c.rect(0, y - band_h, w, band_h, fill=1, stroke=0)
    c.setFillColor(HexColor("#FFFFFF"))
    c.setFont("Helvetica-Bold", 22)
    c.drawCentredString(w / 2, y - 13 * mm, risk.upper())
    c.setFont("Helvetica", 10)
    c.drawCentredString(w / 2, y - 19 * mm, f"{record['confidence']*100:.0f}% model confidence")
    y -= band_h + 8 * mm

    # ── Patient details grid ──
    c.setFillColor(SLATE)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(margin, y, "PATIENT & CONTEXT")
    y -= 6 * mm
    c.setFont("Helvetica", 9)
    col2 = margin + 85 * mm
    rows = [
        ("Village", record.get("village") or "—", "ASHA ID", record.get("asha_id") or "—"),
        ("Age", f"{record['age']:.0f} years", "Assessed", record["created_at"]),
    ]
    for left_l, left_v, right_l, right_v in rows:
        c.setFillColor(HexColor("#7A8A99")); c.drawString(margin, y, left_l)
        c.setFillColor(SLATE); c.drawString(margin, y - 4.5*mm, left_v)
        c.setFillColor(HexColor("#7A8A99")); c.drawString(col2, y, right_l)
        c.setFillColor(SLATE); c.drawString(col2, y - 4.5*mm, right_v)
        y -= 11 * mm

    # ── Vitals grid ──
    y -= 2 * mm
    c.setFillColor(SLATE)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(margin, y, "VITALS")
    y -= 6 * mm
    vitals = [
        ("Blood Pressure", f"{record['systolic_bp']:.0f}/{record['diastolic_bp']:.0f} mmHg"),
        ("Blood Sugar", f"{record['bs']:.1f} mmol/L"),
        ("Body Temp", f"{record['body_temp']:.1f} °F"),
        ("Heart Rate", f"{record['heart_rate']:.0f} bpm"),
    ]
    vw = (w - 2 * margin) / 4
    for i, (label, value) in enumerate(vitals):
        x = margin + i * vw
        c.setFillColor(WARM_WHITE)
        c.roundRect(x, y - 16 * mm, vw - 4 * mm, 16 * mm, 2 * mm, fill=1, stroke=0)
        c.setFillColor(HexColor("#7A8A99")); c.setFont("Helvetica", 7)
        c.drawString(x + 3 * mm, y - 6 * mm, label)
        c.setFillColor(SLATE); c.setFont("Helvetica-Bold", 12)
        c.drawString(x + 3 * mm, y - 12 * mm, value)
    y -= 16 * mm + 8 * mm

    # ── Recommended action ──
    c.setFillColor(RISK_COLORS.get(risk, SLATE))
    c.rect(margin, y - 14 * mm, 1.2 * mm, 14 * mm, fill=1, stroke=0)
    c.setFillColor(HexColor("#7A8A99")); c.setFont("Helvetica", 7)
    c.drawString(margin + 5 * mm, y - 5 * mm, "RECOMMENDED ACTION")
    c.setFillColor(SLATE); c.setFont("Helvetica-Bold", 10)
    c.drawString(margin + 5 * mm, y - 11 * mm, _wrap_first(record["action"], 85))
    y -= 14 * mm + 8 * mm

    # ── Clinical flags ──
    flags = record.get("flags") or []
    if flags:
        c.setFillColor(SLATE); c.setFont("Helvetica-Bold", 11)
        c.drawString(margin, y, "CLINICAL FLAGS")
        y -= 6 * mm
        c.setFont("Helvetica", 9)
        for flag in flags:
            c.setFillColor(RISK_COLORS.get(risk, SLATE))
            c.circle(margin + 1*mm, y + 1.5*mm, 0.8*mm, fill=1, stroke=0)
            c.setFillColor(SLATE)
            c.drawString(margin + 5 * mm, y, _wrap_first(flag, 95))
            y -= 6 * mm

    # ── Notes ──
    notes = record.get("notes") or ""
    if notes:
        y -= 2 * mm
        c.setFillColor(SLATE); c.setFont("Helvetica-Bold", 11)
        c.drawString(margin, y, "ASHA WORKER NOTES")
        y -= 6 * mm
        c.setFont("Helvetica-Oblique", 9)
        c.drawString(margin, y, _wrap_first(notes, 100))
        y -= 6 * mm

    if record.get("flagged"):
        y -= 4 * mm
        c.setFillColor(HexColor("#FCE4E4"))
        c.roundRect(margin, y - 10 * mm, w - 2 * margin, 10 * mm, 2 * mm, fill=1, stroke=0)
        c.setFillColor(HexColor("#C0392B")); c.setFont("Helvetica-Bold", 9)
        c.drawString(margin + 4 * mm, y - 6.5 * mm, "AUTO-FLAGGED FOR REFERRAL")

    # ── Footer ──
    c.setFillColor(HexColor("#7A8A99"))
    c.setFont("Helvetica", 7)
    footer_y = 14 * mm
    c.drawString(margin, footer_y, f"Generated by GiriSwasth · {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    c.drawString(margin, footer_y - 4 * mm,
                 "This is a decision-support estimate, not a clinical diagnosis. Always use ASHA worker judgement.")

    c.showPage()
    c.save()
    return buf.getvalue()


def _wrap_first(text: str, max_chars: int) -> str:
    """Simple single-line truncation with ellipsis for fields we don't multi-line wrap."""
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"
