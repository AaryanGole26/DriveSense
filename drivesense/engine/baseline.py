"""Learn what this driver looks like when awake, so everything after is relative to them.

A fixed eye-aspect-ratio cut-off (the usual 0.2 or 0.25) calls people with naturally
narrow eyes drowsy all day. The baseline is taken once, from the start of the trip,
and then frozen: letting it keep adapting would teach it that drooping lids are normal.
"""
from __future__ import annotations

from ..config import Config
from ..signals import Frame

DEFAULT_EAR = 0.28
CLOSED_RATIO = 0.45  # a shut eye still measures about this share of the open one


def _quantile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


class Baseline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.ear, self.yaw, self.pitch, self.gx, self.gy = DEFAULT_EAR, 0.0, 0.0, 0.0, 0.0
        # The eye network was trained on infrared close-ups. On some webcams it is unsure even
        # about wide-open eyes, so calibration also decides how far to believe it.
        self.net_open, self.net_trust = 1.0, 0.5
        self.blink_s: float | None = None
        self.ready = False
        self._ear, self._yaw, self._pitch, self._gx, self._gy, self._net = [], [], [], [], [], []
        self._seen, self._frames = 0.0, 0

    @property
    def progress(self) -> float:
        return 1.0 if self.ready else min(1.0, self._seen / self.cfg.calibration_s)

    @property
    def usable(self) -> bool:
        """Too early to judge anyone in the first seconds: they are still looking at the start button."""
        return self.ready or self._seen >= self.cfg.settle_s

    def update(self, f: Frame, dt: float) -> None:
        if self.ready or not f.face:
            return
        self._seen += dt
        self._frames += 1
        self._yaw.append(f.yaw)
        self._pitch.append(f.pitch)
        self._gx.append(f.gaze_x)
        self._gy.append(f.gaze_y)
        if f.ear is not None:
            self._ear.append(f.ear)
        if f.p_open is not None:
            self._net.append(f.p_open)
        done = self._seen >= self.cfg.calibration_s
        # A working estimate from the fifth second on, refined twice a second until it freezes.
        if done or (self.usable and self._frames % 15 == 0):
            # Medians, so a mirror check or a blink during calibration changes nothing.
            self.yaw, self.pitch = _quantile(self._yaw, 0.5), _quantile(self._pitch, 0.5)
            self.gx, self.gy = _quantile(self._gx, 0.5), _quantile(self._gy, 0.5)
            if len(self._ear) > 20:
                # Clamp: someone who is already half asleep at the start must not set the bar.
                self.ear = min(0.45, max(0.15, _quantile(self._ear, 0.7)))
            if len(self._net) > 20:
                self.net_open = max(0.3, _quantile(self._net, 0.7))
                self.net_trust = 0.5 * min(1.0, max(0.0, (self.net_open - 0.4) / 0.4))
            self.ready = done

    def openness(self, f: Frame) -> float | None:
        """0 = shut, 1 = as open as this driver's normal. None = cannot tell."""
        shape = net = None
        if f.ear is not None:
            shape = min(1.0, max(0.0, (f.ear / self.ear - CLOSED_RATIO) / (1 - CLOSED_RATIO)))
        if f.p_open is not None:
            net = min(1.0, f.p_open / self.net_open)
        if shape is None or net is None:
            return shape if net is None else net
        return (1 - self.net_trust) * shape + self.net_trust * net
