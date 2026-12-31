"""Turn a stream of frames into the behaviours that matter: closures, glances, yawns, nods."""
from __future__ import annotations

from collections import deque

from ..config import Config
from ..signals import Frame
from .baseline import Baseline


class Window:
    """Events with a duration, kept for a fixed time."""

    def __init__(self, seconds: float):
        self.seconds, self.items = seconds, deque()

    def add(self, t: float, value: float = 1.0):
        self.items.append((t, value))

    def trim(self, t: float):
        while self.items and self.items[0][0] < t - self.seconds:
            self.items.popleft()

    def total(self) -> float:
        return sum(v for _, v in self.items)

    def mean(self) -> float:
        return self.total() / len(self.items) if self.items else 0.0

    def __len__(self):
        return len(self.items)


class Eyes:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.openness: float | None = 1.0
        self.closed, self.closed_for = False, 0.0
        self.hidden_for = 0.0
        self.just_ended = 0.0                       # length of a closure that finished on this frame
        self._seen, self._shut = Window(cfg.perclos_window_s), Window(cfg.perclos_window_s)
        self.blinks, self.long = Window(60), Window(180)
        self._last_t = 0.0

    def update(self, f: Frame, dt: float, base: Baseline, reading: bool):
        self.just_ended = 0.0
        o = base.openness(f) if f.face else None
        for w in (self._seen, self._shut, self.blinks, self.long):
            w.trim(f.t)
        if o is None:
            if f.face:
                self.hidden_for += dt
            # A face that vanishes mid-closure has slumped out of view, not woken up.
            if self.closed and not f.face:
                self.closed_for += dt
            else:
                self.closed, self.closed_for = False, 0.0
            self.openness = None
            return
        self.hidden_for = 0.0
        self.openness = o
        low = self.cfg.close_below_reading if reading else self.cfg.close_below
        shut = o < (self.cfg.reopen_above if self.closed and not reading else low)
        self._seen.add(f.t, dt)
        if shut:
            self._shut.add(f.t, dt)
            self.closed_for = self.closed_for + dt if self.closed else dt
        elif self.closed:
            self.just_ended = self.closed_for
            self.blinks.add(f.t, self.closed_for)
            if self.closed_for >= self.cfg.long_blink_s:
                self.long.add(f.t, self.closed_for)
            self.closed_for = 0.0
        self.closed = shut

    @property
    def perclos(self) -> float | None:
        """Share of the last minute with the eyes shut. None until there is enough to go on."""
        if self.hidden_for > self.cfg.eyes_hidden_s:
            return None
        seen = self._seen.total()
        return self._shut.total() / seen if seen >= 15 else None

    @property
    def blink_s(self) -> float:
        return self.blinks.mean()


class Attention:
    """A two-second budget that drains while looking away and refills on the road."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.buffer = cfg.buffer_s
        self.zone, self.zone_for = "road", 0.0
        self.away_for, self._on_for = 0.0, 0.0
        self.away = Window(cfg.vats_window_s)
        self.reading = False
        self._recent = deque(maxlen=60)

    def classify(self, f: Frame, base: Baseline) -> str:
        c = self.cfg
        yaw = f.yaw - base.yaw + 18 * (f.gaze_x - base.gx)
        pitch = f.pitch - base.pitch + 14 * (f.gaze_y - base.gy)
        if pitch < c.down_pitch:
            return "down"
        if abs(yaw) > c.shoulder_yaw:
            return "shoulder"
        if abs(yaw) > c.road_yaw:
            return "mirror"
        return "dash" if pitch < c.dash_pitch else "road"

    def update(self, f: Frame, dt: float, base: Baseline, openness: float | None):
        c = self.cfg
        self.away.trim(f.t)
        if not f.face:
            self.zone, self.reading = "unseen", False
            return
        zone = self.classify(f, base)
        self._recent.append((f.t, 1.0 if openness is None else openness))
        if zone == "down" and self.zone != "down":
            # Eyes open as the head went down: looking at something. Shut first: nodding off.
            # Lids fall together with the gaze, so judge by how they were just before.
            before = [o for t, o in self._recent if 0.25 <= f.t - t <= 0.8]
            self.reading = max(before, default=1.0) > 0.6
        elif zone != "down":
            self.reading = False
        self.zone_for = self.zone_for + dt if zone == self.zone else dt
        self.zone = zone
        if zone == "road":
            self._on_for += dt
            if self._on_for >= 0.4:          # a flick through straight-ahead is not a look at the road
                self.away_for = 0.0
            if self._on_for >= c.buffer_latency_s:
                self.buffer = min(c.buffer_s, self.buffer + dt)
            return
        self._on_for = 0.0
        self.away_for += dt
        free = zone in ("mirror", "dash") and self.zone_for <= c.mirror_grace_s
        if not free:
            self.buffer = max(0.0, self.buffer - dt)
            self.away.add(f.t, dt)

    @property
    def away_total(self) -> float:
        return self.away.total()


class Mouth:
    def __init__(self, cfg: Config):
        self.cfg, self.open_for, self.yawns, self.yawned = cfg, 0.0, Window(600), False

    def update(self, f: Frame, dt: float):
        self.yawned = False
        self.yawns.trim(f.t)
        if f.face and f.mouth > self.cfg.yawn_mouth:
            before = self.open_for
            self.open_for += dt
            if before < self.cfg.yawn_s <= self.open_for:
                self.yawns.add(f.t)
                self.yawned = True
        else:
            self.open_for = 0.0


class Nods:
    """The head sinks slowly and snaps back. A deliberate look down goes down as fast as it comes up."""

    def __init__(self, cfg: Config):
        self.cfg, self.events, self.nodded = cfg, Window(300), False
        self._low, self._start = 0.0, None

    def update(self, f: Frame, base: Baseline, openness: float | None):
        self.nodded = False
        self.events.trim(f.t)
        if not f.face:
            return
        p = f.pitch - base.pitch
        if p < -5:
            if self._start is None:
                self._start, self._low, self._low_t = f.t, p, f.t
                self._lids = []
            if p < self._low:
                self._low, self._low_t = p, f.t
            if openness is not None:
                self._lids.append(openness)
        elif self._start is not None:
            sink, snap = self._low_t - self._start, f.t - self._low_t
            heavy = not self._lids or sum(self._lids) / len(self._lids) < 0.5
            if self._low < -self.cfg.nod_drop_deg and sink > 0.5 and snap < min(0.7, sink) and heavy:
                self.events.add(f.t)
                self.nodded = True
            self._start = None
