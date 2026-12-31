"""The engine as the website uses it: Python running inside the visitor's browser (Pyodide).

JSON in, JSON out. The page measures the face; every decision is made here, by the same
Engine the desktop app runs.
"""
import json

from . import places
from .engine import Engine
from .engine.styles import StyleMemory
from .signals import Frame
from .summary import TripSummary


class Live:
    def __init__(self, lang="en", styles="null"):
        self.engine = Engine(lang=lang if lang in ("en", "hi") else "en", styles=StyleMemory(json.loads(styles)))
        self.summary, self.last = TripSummary(), 0.0

    def step(self, frame: str) -> str:
        f = Frame(**json.loads(frame))
        snap = self.engine.step(f)
        self.summary.add(snap, max(0.0, f.t - self.last))
        self.last = f.t
        return json.dumps({**snap, "log": self.engine.events[-30:]})

    def acknowledge(self):
        self.engine.acknowledge()

    def end(self) -> str:
        return json.dumps({"summary": self.summary.result(self.engine.events), "styles": self.engine.styles.counts})


def stops_query(lat, lon) -> str:
    return places._query(lat, lon, 12000)


def stops(lat, lon, answer: str) -> str:
    return json.dumps(places.rest_stops(lat, lon, fetch=lambda _: json.loads(answer)))
