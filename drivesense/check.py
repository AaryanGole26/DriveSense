"""Run every simulated situation and say whether the engine did the right thing."""
from .simulate import SCENES, run


def results():
    for s in SCENES:
        seen, first = set(), {}
        for snap, _ in run(s):
            if snap["state"] not in seen:
                first[snap["state"]] = snap["t"]
            seen.add(snap["state"])
        yield s, set(s.expect) - seen, seen & set(s.never), first


def main() -> int:
    bad = 0
    for s, missing, wrong, first in results():
        ok = not missing and not wrong
        bad += not ok
        path = ", ".join(f"{k} {t:.0f}s" for k, t in first.items())
        print(f"{'pass' if ok else 'FAIL'}  {s.title:32s} {path}")
        if not ok:
            print(f"      missing {sorted(missing)}  should not appear {sorted(wrong)}")
    return bad
