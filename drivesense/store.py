"""Trip history in SQLite. Numbers and events only; there is no column that could hold an image."""
from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

from .summary import TripSummary  # noqa: F401


class Store:
    def __init__(self, path: str | Path | None = None):
        path = Path(path or Path(os.environ.get("DRIVESENSE_HOME", Path.home() / ".drivesense")) / "trips.db")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS trip(id INTEGER PRIMARY KEY, started REAL, seconds REAL, source TEXT, summary TEXT);
            CREATE TABLE IF NOT EXISTS event(trip INTEGER, t REAL, kind TEXT, level INTEGER, title TEXT, reason TEXT);
            CREATE TABLE IF NOT EXISTS memory(key TEXT PRIMARY KEY, value TEXT);""")

    def save_trip(self, source: str, seconds: float, summary: dict, events: list[dict]) -> int:
        with self.db:
            cur = self.db.execute("INSERT INTO trip(started,seconds,source,summary) VALUES(?,?,?,?)",
                                  (time.time() - seconds, seconds, source, json.dumps(summary)))
            self.db.executemany("INSERT INTO event VALUES(?,?,?,?,?,?)",
                                [(cur.lastrowid, e["t"], e["kind"], e["level"], e["title"], e["reason"]) for e in events])
        return cur.lastrowid

    def trips(self, limit=20) -> list[dict]:
        rows = self.db.execute("SELECT id,started,seconds,source,summary FROM trip ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(id=i, started=s, seconds=d, source=src, **json.loads(j)) for i, s, d, src, j in rows]

    def events(self, trip: int) -> list[dict]:
        rows = self.db.execute("SELECT t,kind,level,title,reason FROM event WHERE trip=? ORDER BY t", (trip,))
        return [dict(zip(("t", "kind", "level", "title", "reason"), r)) for r in rows]

    def get(self, key, default=None):
        r = self.db.execute("SELECT value FROM memory WHERE key=?", (key,)).fetchone()
        return json.loads(r[0]) if r else default

    def put(self, key, value):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO memory VALUES(?,?)", (key, json.dumps(value)))
