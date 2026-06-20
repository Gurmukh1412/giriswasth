"""
app/db/database.py
SQLite connection + table creation. Called once at startup.
"""

import sqlite3
import os

_BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.join(_BASE, "giriswasth.db")


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db():
    """Create tables if they don't exist."""
    conn = get_connection()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS triage_records (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            village     TEXT    NOT NULL DEFAULT '',
            asha_id     TEXT    NOT NULL DEFAULT '',
            age         REAL    NOT NULL,
            systolic_bp REAL    NOT NULL,
            diastolic_bp REAL   NOT NULL,
            bs          REAL    NOT NULL,
            body_temp   REAL    NOT NULL,
            heart_rate  REAL    NOT NULL,
            risk_level  TEXT    NOT NULL,
            confidence  REAL    NOT NULL,
            urgency     INTEGER NOT NULL,
            flags       TEXT    NOT NULL,
            action      TEXT    NOT NULL,
            flagged     INTEGER NOT NULL DEFAULT 0,
            notes       TEXT    NOT NULL DEFAULT '',
            created_at  TEXT    NOT NULL DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_triage_created  ON triage_records(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_triage_risk     ON triage_records(risk_level);
        CREATE INDEX IF NOT EXISTS idx_triage_village  ON triage_records(village);
        CREATE INDEX IF NOT EXISTS idx_triage_flagged  ON triage_records(flagged);
    """)
    conn.commit()
    conn.close()
