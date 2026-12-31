"""Record every situation from the real engine, so the dashboard can run without Python.

    python -m drivesense.export_demo        # writes drivesense/web/demo/*.json
"""
import json
from pathlib import Path

from .simulate import SCENES, run
from .store import TripSummary

OUT = Path(__file__).resolve().parent / "web" / "demo"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    for s in SCENES:
        summary, frames, prev, held = TripSummary(), [], {}, {}
        base, hi = None, _lines()
        for i, (snap, eng) in enumerate(run(s)):
            if base is None:      # keep the alert that is already up when the curtain rises
                base = len(eng.events) - (1 if snap["level"] and eng.events else 0)
            summary.add(snap, 1 / 20)
            for k in ("say", "sound", "seat"):
                if snap[k]:
                    held[k] = snap[k]
            if i % 2:
                continue
            snap = {**snap, "say": held.get("say"), "sound": held.get("sound"), "seat": held.get("seat", False),
                    "say_hi": hi.get(held.get("say")), "events": len(eng.events) - base}
            held = {}
            frames.append({k: v for k, v in snap.items() if prev.get(k, "~") != v})   # only what changed
            prev = snap
        log = [{**e, "t": round(e["t"] - s.warmup, 1)} for e in eng.events[base:]]
        (OUT / f"{s.key}.json").write_text(json.dumps(dict(frames=frames, log=log, summary=summary.result(eng.events[base:])),
                                                      separators=(",", ":"), ensure_ascii=False))
        index.append(dict(key=s.key, title=s.title, where=s.where, what=s.what, helps=s.helps, seconds=s.seconds, hour=s.hour))
    (OUT / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1))
    (OUT.parent / "live" / "engine.json").write_text(engine_bundle(), encoding="utf-8")
    print(f"{len(index)} situations, {sum(f.stat().st_size for f in OUT.glob('*.json')) // 1024} KB in {OUT}")


ENGINE = ("__init__", "config", "signals", "phrases", "places", "summary", "browser",
          "engine/__init__", "engine/baseline", "engine/core", "engine/fatigue", "engine/styles", "engine/trackers")


def engine_bundle() -> str:
    """The engine's own source files, for the website to run as they are."""
    root = Path(__file__).resolve().parent
    return json.dumps({f"drivesense/{n}.py": (root / f"{n}.py").read_text(encoding="utf-8") for n in ENGINE}, ensure_ascii=False)


def _lines():
    from .phrases import SAY
    return {SAY["en"][k]: SAY["hi"][k] for k in SAY["en"]}


if __name__ == "__main__":
    main()
