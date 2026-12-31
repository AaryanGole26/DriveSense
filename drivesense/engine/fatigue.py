"""One drowsiness score from several weak signs, and a forecast of where it is heading."""
from __future__ import annotations

import math
from collections import deque


def ramp(x, lo, hi):
    return min(1.0, max(0.0, (x - lo) / (hi - lo)))


def body_clock(hour: float) -> float:
    """0..1. Sleepiness peaks before dawn, with a smaller dip mid-afternoon."""
    def bump(centre, width, height):
        d = min(abs(hour - centre), 24 - abs(hour - centre))
        return height * math.exp(-(d / width) ** 2)
    return min(1.0, bump(3.5, 2.6, 1.0) + bump(15.0, 1.6, 0.45))


# How much each sign can contribute on its own. Hand-set, not learned: no public dataset
# has these signs together with real driving outcomes. docs/DATASETS.md says how to fit them.
WEIGHTS = {
    "eyes shut": 0.70, "slow blinks": 0.35, "long closures": 0.45,
    "yawns": 0.25, "head nods": 0.40, "microsleeps": 0.70,
}


class Fatigue:
    def __init__(self):
        self.score, self.parts = 0.0, {}
        self._minutes = deque(maxlen=12)
        self._next = 60.0
        self._due: float | None = None      # when, in trip seconds, the trend reaches the line
        self._now = 0.0

    def update(self, t, dt, eyes, blink_base, yawns, nods, microsleeps, hour):
        p = eyes.perclos
        ratio = eyes.blink_s / blink_base if blink_base and len(eyes.blinks) >= 4 else 1.0
        x = {
            "eyes shut": ramp(p or 0.0, 0.07, 0.22),
            "slow blinks": ramp(ratio, 1.4, 2.6),
            "long closures": ramp(len(eyes.long), 0, 4),
            "yawns": ramp(yawns, 1, 5),
            "head nods": ramp(nods, 0, 3),
            "microsleeps": ramp(microsleeps, 0, 2),
        }
        clear = 1.0
        for k, v in x.items():
            clear *= 1 - WEIGHTS[k] * v
        # Hour and time at the wheel raise suspicion but can never raise an alarm alone (cap 20).
        context = min(1.0, 0.7 * body_clock(hour) + 0.5 * ramp(t / 3600, 1, 4))
        target = 100 * (1 - clear * (1 - 0.2 * context))
        self.score += (target - self.score) * (1 - math.exp(-dt / 8))
        self.parts = {k: round(WEIGHTS[k] * v, 3) for k, v in x.items()}
        if t >= self._next:
            self._next = t + 60
            self._minutes.append((t / 60, self.score))
            eta = self._forecast()
            self._due = None if eta is None else t + eta * 60
        self._now = t

    def _forecast(self, line=60.0):
        """Minutes until the score reaches the stop-now line, or None when there is no clear trend."""
        pts = list(self._minutes)
        if len(pts) < 5 or self.score >= line:
            return None
        n = len(pts)
        mx, my = sum(a for a, _ in pts) / n, sum(b for _, b in pts) / n
        sxx = sum((a - mx) ** 2 for a, _ in pts)
        sxy = sum((a - mx) * (b - my) for a, b in pts)
        syy = sum((b - my) ** 2 for _, b in pts)
        slope = sxy / sxx
        if slope < 0.5 or syy == 0 or sxy * sxy / (sxx * syy) < 0.6:
            return None
        eta = (line - self.score) / slope
        return eta if eta <= 90 else None

    @property
    def eta_min(self) -> int | None:
        if self._due is None or self.score >= 60:
            return None
        return max(1, round((self._due - self._now) / 60))

    def why(self, n=2):
        top = sorted(self.parts.items(), key=lambda kv: -kv[1])
        return [k for k, v in top[:n] if v > 0.04]
