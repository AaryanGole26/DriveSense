"""Learn which kind of gentle alert this driver actually responds to.

Each style keeps a count of quick recoveries and slow ones, and the next alert is
drawn by Thompson sampling: mostly the best so far, sometimes another in case it has
changed. Only levels 1 and 2 are ever chosen this way. An alarm uses everything.
"""
from __future__ import annotations

import random

STYLES = ("chime", "voice", "seat")
QUICK_S = 1.5


class StyleMemory:
    def __init__(self, counts: dict | None = None, seed: int | None = None):
        self.counts = {s: list((counts or {}).get(s, (1, 1))) for s in STYLES}
        self._rng = random.Random(seed)
        self._open: tuple[str, float] | None = None

    def choose(self, t: float) -> str:
        s = max(STYLES, key=lambda k: self._rng.betavariate(*self.counts[k]))
        self._open = (s, t)
        return s

    def recovered(self, t: float) -> float | None:
        if not self._open:
            return None
        style, since = self._open
        self._open = None
        self.counts[style][0 if t - since <= QUICK_S else 1] += 1
        return t - since

    def best(self) -> str | None:
        """Only claim a favourite once there is evidence for it."""
        if sum(a + b - 2 for a, b in self.counts.values()) < 6:
            return None
        return max(STYLES, key=lambda k: self.counts[k][0] / sum(self.counts[k]))
