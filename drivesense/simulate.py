"""Real situations, acted out by a simulated driver and judged by the real engine.

Only the driver is simulated. Every alert, reason and score you see comes out of the
same Engine that runs on the camera, and the driver reacts to it: a woken driver opens
their eyes, a stopping car really slows. Two scenes exist to catch false alarms.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Iterator

from .engine import Engine
from .engine.styles import StyleMemory
from .signals import Frame

HZ = 20


class Driver:
    """A face with habits: blinks, small head movements, and whatever the scene tells it to do."""

    def __init__(self, seed: int, hour: float, speed: float):
        self.r = random.Random(seed)
        self.hour0, self.speed, self.cruise = hour, speed, speed
        self.lids, self.sag, self.yaw, self.pitch, self.roll = 1.0, 0.0, 0.0, 0.0, 0.0
        self.to = [0.0, 0.0, 0.0]           # where the head is heading: yaw, pitch, roll
        self.quick = 9.0                    # how fast it gets there
        self.ear_open, self.glasses, self.phone, self.tension, self.mouth = 0.29, False, 0.0, 0.2, 0.05
        self.blink_every, self.blink_len = 3.6, 0.17
        self.shut_until = -1.0
        self.face, self.light = True, 0.55
        self._next_blink, self._blink_end = 1.0, -1.0
        self._yawn = (-1.0, -1.0)
        self.now = 0.0

    def look(self, yaw=0.0, pitch=0.0, roll=0.0, quick=9.0):
        self.to, self.quick = [yaw, pitch, roll], quick

    def shut(self, seconds):
        self.shut_until = self.now + seconds

    def wake(self):
        self.shut_until = self.now

    def yawn(self, seconds=3.2):
        self._yawn = (self.now, self.now + seconds)

    def frame(self, t: float, dt: float, car: dict) -> Frame:
        self.now, r = t, self.r
        k = 1 - math.exp(-dt * self.quick)
        self.yaw += (self.to[0] - self.yaw) * k
        self.pitch += (self.to[1] - self.pitch) * k
        self.roll += (self.to[2] - self.roll) * k
        if t >= self._next_blink:
            self._blink_end = t + self.blink_len * r.uniform(0.8, 1.25)
            self._next_blink = t + self.blink_every * r.uniform(0.6, 1.5)
        want = 0.0 if t < self.shut_until or t < self._blink_end else 1.0 - self.sag
        if self.pitch < -15 and want > 0:
            want = min(want, 0.45)           # lids follow the gaze down
        self.lids += (want - self.lids) * (1 - math.exp(-dt * 28))
        target = 0.0 if car.get("slow") else self.cruise
        pace = 7.0 if car.get("slow") else 5.0   # km/h per second: a gentle stop
        self.speed += max(-pace * dt, min(pace * dt, target - self.speed))
        m = self.mouth
        if self._yawn[0] <= t < self._yawn[1]:
            m = 0.05 + 0.8 * math.sin(math.pi * (t - self._yawn[0]) / (self._yawn[1] - self._yawn[0])) ** 0.5
        n = r.gauss
        see = self.face and not self.glasses
        return Frame(
            t=t, face=self.face, ear=self.ear_open * (0.42 + 0.58 * self.lids) + n(0, 0.005) if see else None,
            p_open=min(1.0, max(0.0, self.lids * 1.25 + n(0, 0.03))) if see else None,
            mouth=max(0.0, m + n(0, 0.01)), yaw=self.yaw + n(0, 0.8) + 1.5 * math.sin(t * 0.7),
            pitch=self.pitch + n(0, 0.6) + math.sin(t * 0.43), roll=self.roll + n(0, 0.5), phone=self.phone,
            tension=min(1.0, max(0.0, self.tension + n(0, 0.03))) if self.face else None,
            speed=max(0.0, self.speed + (n(0, 0.2) if self.speed > 1 else 0)),
            hour=(self.hour0 + t / 3600) % 24, light=self.light)


@dataclass(frozen=True)
class Scene:
    key: str
    title: str
    where: str
    what: str      # what the driver does
    helps: str     # what the car does about it
    hour: float
    speed: float
    seconds: float
    script: Callable[[Driver, float, dict], None]
    warmup: float = 40.0
    seed: int = 1
    expect: tuple = ()      # states that must appear
    never: tuple = ()       # states that must not


def _awake(snap):
    return snap.get("level", 0) >= 3


# Each script gets t counted from the start of the visible part; warm-up is negative.
def _night(d, t, s):
    d.light = 0.16
    tired = min(1.0, max(0.0, (t + 660) / 700))
    d.sag, d.blink_len, d.blink_every = 0.25 * tired, 0.17 + 0.2 * tired, 3.6 - 0.6 * tired
    if _at(t, -420) or _at(t, -170) or _at(t, 6):
        d.yawn()
    if _at(t, 18):
        d.shut(0.8); d.look(pitch=-20, quick=2.2)
    if _at(t, 19.4):
        d.look(quick=13)
    if _at(t, 31):
        d.shut(20); d.look(pitch=-15, roll=5, quick=1.2)
    if t > 31 and _awake(s) and s["shut"] > 1.6:   # the alarm wakes them
        d.wake(); d.look(quick=14)
    if t > 33:
        d.sag = 0.1
    if t > 52:                                      # they take the rest stop
        d.cruise = 0


def _phone(d, t, s):
    if _at(t, 7):
        d.phone = 0.93; d.look(9, -27)
    if t > 7 and s.get("state") in ("distracted", "phone") and s.get("away", 0) > 2.6:
        d.look()
    if _at(t, 15):
        d.phone = 0.04
    if _at(t, 26):
        d.phone = 0.9; d.look(8, -25)
    if _at(t, 28.6):
        d.phone = 0.03; d.look()


def _collapse(d, t, s):
    if _at(t, 9):
        d.look(-6, -34, 31, quick=2.2)
    if _at(t, 10):
        d.sag = 0.7


def _jam(d, t, s):
    d.cruise = 9 + 8 * math.sin(t / 5) if t < 62 else 26
    calm = min(1.0, max(0.0, (t - 26) / 30))
    d.tension = 0.8 - 0.45 * calm if t > 2 else 0.35
    d.blink_every = 2.6 + calm
    if _at(t, 12) or _at(t, 34):
        d.look(-34, 0)
    if _at(t, 12.8) or _at(t, 34.7):
        d.look()


def _sunglasses(d, t, s):
    d.light = 0.85
    if t >= 0:
        d.glasses = True
    if _at(t, 22):
        d.look(pitch=-24, quick=1.5)
    if _at(t, 24.4):
        d.look(quick=13)
    if _at(t, 38):
        d.look(pitch=-24, quick=1.4)
    if t > 38 and s.get("state") == "distracted":
        d.look(quick=13)


def _kids(d, t, s):
    # Many short looks round. None breaks the single-glance limit; together they do.
    for start in (5, 10, 15, 20, 25):
        if _at(t, start):
            d.look(62, -4)
        if _at(t, start + 2.7):
            d.look()
    if s.get("state") == "distracted":
        d.look()


def _singing(d, t, s):
    if t > 0:
        d.mouth = 0.06 + 0.62 * max(0.0, math.sin(t * 5.1)) * (0.6 + 0.4 * math.sin(t * 0.9))
        d.look(4 * math.sin(t * 1.7), 3 * math.sin(t * 2.3), 5 * math.sin(t * 1.7))


def _lanes(d, t, s):
    for start, yaw in ((4, 32), (6.2, -40), (12, 64), (18, 34), (24, -38), (30, 66)):
        if _at(t, start):
            d.look(yaw)
        if _at(t, start + 0.8):
            d.look()


def _narrow(d, t, s):
    d.ear_open = 0.185      # a fixed 0.20 cut-off calls this driver asleep all day
    if _at(t, 14):
        d.look(30)
    if _at(t, 14.8):
        d.look()


def _layby(d, t, s):
    d.cruise = 0
    d.light = 0.2
    if _at(t, 6):
        d.shut(34); d.look(-8, 10, 12, quick=1)
    if _at(t, 40):
        d.look()


def _ignored(d, t, s):
    if _at(t, 6):
        d.look(-20, -30, quick=6)
    if s.get("state") == "takeover" and s.get("speed", 99) < 42:
        d.look(quick=14)


def _at(t, when):
    return when <= t < when + 1 / HZ


SCENES = [
    Scene("night", "Falling asleep at 2:40 am", "Samruddhi Expressway, 95 km/h",
          "Nine hours at the wheel. Blinks get slower, a yawn, a nod, then both eyes close.",
          "Suggests a stop while there is still time, wakes the driver, then finds somewhere to nap.",
          2.67, 95, 78, _night, warmup=780, seed=3, expect=("tired", "microsleep", "drowsy")),
    Scene("phone", "Reading a message", "Eastern Freeway, 68 km/h",
          "Picks up the phone, looks down for longer than the legal limit, then does it again.",
          "Names the phone, not just “distraction”, and measures how quickly the driver looks up.",
          18.4, 68, 38, _phone, seed=5, expect=("phone",), never=("microsleep", "asleep", "takeover")),
    Scene("collapse", "Collapsing at the wheel", "Pune bypass, 82 km/h",
          "A sudden medical emergency. The driver slumps sideways and does not come back.",
          "Warns, counts down, then stops the car in its lane with hazards on and a help message ready.",
          11.2, 82, 46, _collapse, seed=8, expect=("unresponsive", "takeover")),
    Scene("jam", "Boiling over in traffic", "Western Express Highway, stop and go",
          "Forty minutes of horns and cutting in. Jaw tight, brow down.",
          "Plays calm audio and one breathing cue. Never an alarm, because stress is not an emergency.",
          19.1, 14, 72, _jam, seed=2, expect=("tense",), never=("drowsy", "tired", "microsleep", "distracted")),
    Scene("sunglasses", "Dark sunglasses", "Coastal Road, 72 km/h",
          "Eyes are hidden, then the head starts to sink.",
          "Says plainly that it cannot see the eyes, and falls back to head movement.",
          16.5, 72, 48, _sunglasses, seed=4, expect=("eyes_hidden", "distracted"), never=("takeover",)),
    Scene("kids", "Turning to the back seat", "Old Mumbai–Pune Highway, 61 km/h",
          "Five quick looks at a crying child. Each one is short enough to seem fine.",
          "Adds the glances up: too many seconds away out of the last thirty.",
          9.0, 61, 40, _kids, seed=6, expect=("distracted",), never=("takeover", "microsleep")),
    Scene("ignored", "Ignoring the warning", "Bandra–Worli Sea Link, 74 km/h",
          "Stares at something in the footwell and does not react to the voice.",
          "Escalates to a countdown and starts braking. Hands back control when the driver looks up.",
          13.3, 74, 42, _ignored, seed=9, expect=("distracted", "unresponsive", "takeover")),
    Scene("layby", "Napping in a lay-by", "Khalapur food plaza, parked",
          "Pulls over and closes both eyes. Exactly what a tired driver should do.",
          "Stays quiet and acts as an alarm clock after 15 minutes.",
          3.4, 0, 46, _layby, seed=7, expect=("parked",), never=("microsleep", "asleep", "drowsy", "takeover")),
    Scene("singing", "Singing along", "Sion–Panvel Highway, 66 km/h",
          "Mouth wide open, head bobbing. Looks like yawning to a simple detector.",
          "Nothing. A yawn holds the mouth open; a song does not.",
          17.0, 66, 40, _singing, seed=11, expect=("attentive",),
          never=("tired", "drowsy", "away", "distracted", "microsleep")),
    Scene("lanes", "Checking mirrors", "Mumbai–Pune Expressway, 88 km/h",
          "Mirror and shoulder checks while overtaking trucks.",
          "Nothing. Good drivers look around, and the first second in a mirror is free.",
          15.2, 88, 38, _lanes, seed=12, expect=("attentive",), never=("away", "distracted", "microsleep")),
    Scene("narrow", "Naturally narrow eyes", "Ghodbunder Road, 54 km/h",
          "Wide awake, but a fixed eye-openness threshold would call this driver asleep.",
          "Nothing. It learned this face in the first 20 seconds and judges against that.",
          12.0, 54, 32, _narrow, seed=13, expect=("attentive",),
          never=("tired", "drowsy", "microsleep", "asleep")),
]
BY_KEY = {s.key: s for s in SCENES}


def run(scene: Scene, lang: str = "en", engine: Engine | None = None) -> Iterator[tuple[dict, Engine]]:
    """Yield (snapshot, engine) for the visible part. The warm-up runs first, unseen."""
    eng = engine or Engine(lang=lang, styles=StyleMemory(seed=scene.seed))
    d = Driver(scene.seed, scene.hour - scene.warmup / 3600, scene.speed)
    dt, snap = 1 / HZ, {}
    for i in range(1, int((scene.warmup + scene.seconds) * HZ) + 1):
        t = i * dt
        shown = round(t - scene.warmup, 4)
        scene.script(d, shown, snap)
        snap = eng.step(d.frame(t, dt, eng.car))
        if shown >= 0:
            yield {**snap, "t": round(shown, 2)}, eng
