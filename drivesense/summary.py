"""Running totals for the trip report. Plain Python, because the browser runs it too."""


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
