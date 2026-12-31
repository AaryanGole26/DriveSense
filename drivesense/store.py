"""Trip history in SQLite. Numbers and events only; there is no column that could hold an image."""
from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path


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


class TripSummary:
    """Running totals for the end-of-trip report."""

    def __init__(self):
        self.moving = self.on_road = self.seen = 0.0
        self.peak, self.blind_m, self.longest_away, self.longest_shut = 0.0, 0.0, 0.0, 0.0
        self._shut, self.sleeps = 0.0, 0

    def add(self, s: dict, dt: float):
        if s["speed"] < 1:
            return
        self.moving += dt
        self.peak = max(self.peak, s["score"])
        if s["face"]:
            self.seen += dt
            self.on_road += dt * (s["zone"] == "road" and s["shut"] < 0.5)
            self.longest_away = max(self.longest_away, s["away"])
        self.longest_shut = max(self.longest_shut, s["shut"])
        if s["shut"] >= 0.5:
            # once a closure outlasts a blink, count it from its first moment
            self.blind_m += (dt if self._shut >= 0.5 else s["shut"]) * s["speed"] / 3.6
        self.sleeps += s["shut"] >= 1.0 > self._shut
        self._shut = s["shut"]

    def result(self, events: list[dict]) -> dict:
        n = lambda *k: sum(e["kind"] in k for e in events)
        return dict(moving_s=round(self.moving), seen=round(self.seen / self.moving, 3) if self.moving else None,
                    on_road=round(self.on_road / self.seen, 3) if self.seen else None, peak=round(self.peak),
                    blind_m=round(self.blind_m), longest_away=round(self.longest_away, 1), longest_shut=round(self.longest_shut, 1),
                    sleeps=self.sleeps, phones=n("phone"), looked_away=n("away", "distracted"), takeovers=n("takeover"))
