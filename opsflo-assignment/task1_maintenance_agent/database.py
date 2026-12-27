"""SQLite storage with parameterised queries and database-level constraints."""
import sqlite3
from contextlib import closing
from pathlib import Path

from models import Record

DB_PATH = Path(__file__).parent / "maintenance.db"
SCHEMA = """CREATE TABLE IF NOT EXISTS maintenance_complaints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('Electrical','Mechanical','Sensor','Unknown')),
    priority TEXT NOT NULL CHECK (priority IN ('Low','Medium','High')),
    reason TEXT NOT NULL,
    method TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"""


def save(record: Record) -> int:
    with closing(sqlite3.connect(DB_PATH)) as db, db:
        db.execute(SCHEMA)
        cursor = db.execute(
            "INSERT INTO maintenance_complaints (complaint,category,priority,reason,method) "
            "VALUES (:complaint,:category,:priority,:reason,:method)",
            record.model_dump(),
        )
        return cursor.lastrowid


def fetch_all() -> list[dict]:
    with closing(sqlite3.connect(DB_PATH)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute(SCHEMA)
        return [dict(r) for r in db.execute("SELECT * FROM maintenance_complaints ORDER BY id")]
