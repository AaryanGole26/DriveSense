"""What the engine is given for each moment. Numbers only: no image ever gets this far."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class Frame:
    t: float                          # seconds since the trip started
    face: bool = True
    ear: Optional[float] = None       # eye aspect ratio, mean of both eyes; None = eyes not visible
    p_open: Optional[float] = None    # eye-state network, 0 closed .. 1 open
    mouth: float = 0.05               # mouth aspect ratio
    yaw: float = 0.0                  # degrees, + is the driver's right
    pitch: float = 0.0                # degrees, + is up
    roll: float = 0.0
    gaze_x: float = 0.0               # iris offset in the eye, -1..1, + right
    gaze_y: float = 0.0               # + up
    phone: float = 0.0                # probability a phone is in hand
    tension: Optional[float] = None   # facial tension, 0..1
    speed: float = 60.0               # km/h
    hour: float = 12.0                # local clock, 0..24
    light: float = 0.5                # mean image brightness 0..1
