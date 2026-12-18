import json
import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path


@contextmanager
def database():
    path = Path(os.getenv("EVALBENCH_DB", "reports/history.sqlite"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=15)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, body TEXT)")
        yield db


def save(report):
    with database() as db:
        db.execute("INSERT INTO runs VALUES (?,?)", (report["id"], json.dumps(report)))


def fetch(key):
    with database() as db:
        row = db.execute("SELECT body FROM runs WHERE id=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None


def history():
    with database() as db:
        return [r[0] for r in db.execute("SELECT id FROM runs ORDER BY rowid DESC LIMIT 100")]
