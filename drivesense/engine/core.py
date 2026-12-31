"""The decision core: one frame in, one snapshot out.

States are checked worst first. Rising is immediate; falling waits for the driver to
stay recovered. Nothing here knows about cameras, sockets or cars, so every rule can
be tested by feeding it numbers.
"""
from __future__ import annotations

from ..config import Config
from ..phrases import HEADLINE, SAY
from ..signals import Frame
from .baseline import Baseline
from .fatigue import Fatigue
from .styles import StyleMemory
from .trackers import Attention, Eyes, Mouth, Nods, Window

LEVEL = {"attentive": 0, "parked": 0, "calibrating": 0, "eyes_hidden": 1, "tense": 1, "away": 1, "tired": 1,
         "distracted": 2, "phone": 2, "drowsy": 2, "unseen": 2,
         "microsleep": 3, "asleep": 3, "unresponsive": 3, "takeover": 4}
# Seconds before the same message is repeated while the state lasts.
REPEAT = {"away": 6, "distracted": 2.5, "phone": 5, "tired": 300, "drowsy": 90, "unseen": 20,
          "microsleep": 1.5, "asleep": 1.5, "unresponsive": 2.5, "takeover": 8, "tense": 120, "eyes_hidden": 600}


class Engine:
    def __init__(self, cfg: Config | None = None, lang: str = "en", styles: StyleMemory | None = None):
        self.cfg, self.lang = cfg or Config(), lang
        self.base, self.eyes = Baseline(self.cfg), Eyes(self.cfg)
        self.attention, self.mouth, self.nods = Attention(self.cfg), Mouth(self.cfg), Nods(self.cfg)
        self.fatigue, self.styles = Fatigue(), styles or StyleMemory()
        self.microsleeps = Window(600)
        self.nudges = Window(600)
        self.state, self.reason, self.since = "calibrating", "", 0.0
        self.events: list[dict] = []
        self.stop_advised = False
        self.car = dict(hazards=False, slow=False, keep_lane=False, cool_air=False, calm_audio=False, help_message=False)
        self.t = 0.0
        self._last_said: dict[str, float] = {}
        self._warned_at = None        # when a look-away warning first went unanswered
        self._alarm_at = None         # when the driver stopped responding
        self._lost_for, self._slumped, self._slump_for = 0.0, False, 0.0
        self._phone_for = self._tense_for = self._parked_for = self._ok_for = 0.0
        self._takeover = False
        self._quiet_until = -1.0
        self._tail = (0.0, 0.0)
        self._nap_told = False
        self._blink_ref: list[float] = []
        self._score_line = False

    # -- driver input -------------------------------------------------------
    def acknowledge(self):
        """The wheel button. It proves someone is there; it does not switch safety off."""
        self._warned_at = self._alarm_at = None
        self._takeover = False
        self._slumped = False
        self._quiet_until = self.t + 60
        if self.eyes.closed:
            self.eyes.closed_for = 0.0
        self._log("ack", 0, "Driver pressed the button")

    # -- main step ----------------------------------------------------------
    def step(self, f: Frame) -> dict:
        c = self.cfg
        dt = min(0.5, max(0.0, f.t - self.t)) if self.t else 0.0
        self.t = f.t
        self.base.update(f, dt)
        opened = self.base.openness(f) if f.face else None
        if not self.base.usable:
            # Nothing measured yet counts for or against the driver.
            self.t = f.t
            self.state, self.reason = "calibrating", "Look at the road while I learn your face."
            self.eyes.openness = opened
            return self._snapshot(f, dict(say=None, sound=None, seat=False))
        self.attention.update(f, dt, self.base, opened)
        self.eyes.update(f, dt, self.base, self.attention.reading)
        self.mouth.update(f, dt)
        self.nods.update(f, self.base, opened)
        for w in (self.microsleeps, self.nudges):
            w.trim(f.t)
        self._learn_blink()
        if f.speed >= c.closure_min_speed and self.eyes.closed and self.eyes.closed_for >= c.microsleep_s \
                and self.eyes.closed_for - dt < c.microsleep_s:
            self.microsleeps.add(f.t)
            self.stop_advised = True
        blink_ref = self.base.blink_s
        if f.speed >= 1:   # a nap in a lay-by is not evidence of falling asleep at the wheel
            self.fatigue.update(f.t, dt, self.eyes, blink_ref, len(self.mouth.yawns), len(self.nods.events),
                                len(self.microsleeps), f.hour)
        self._timers(f, dt)
        state, reason = self._decide(f)
        spoken = self._respond(state, reason, f)
        return self._snapshot(f, spoken)

    def _learn_blink(self):
        if self.base.blink_s is None and 0 < self.eyes.just_ended < self.cfg.long_blink_s:
            self._blink_ref.append(self.eyes.just_ended)
            if len(self._blink_ref) >= 12:
                self.base.blink_s = max(0.12, sorted(self._blink_ref)[len(self._blink_ref) // 2])

    def _timers(self, f: Frame, dt: float):
        c = self.cfg
        if f.face:
            self._tail = (f.pitch - self.base.pitch, f.roll)
            self._lost_for = 0.0
            # Head down AND fallen sideways is not how anyone reads a phone.
            slump = self._tail[0] < -20 and abs(f.roll) > 20
            self._slump_for = self._slump_for + dt if slump else 0.0
            if not (self._tail[0] < -20 or abs(f.roll) > 25):
                self._slumped = False
        else:
            if self._lost_for == 0:
                # How the head was when it disappeared tells a slump from a blocked camera.
                self._slumped = self._tail[0] < -20 or abs(self._tail[1]) > 25 or self.eyes.closed
            self._lost_for += dt
        self._phone_for = self._phone_for + dt if f.phone > 0.5 else 0.0
        self._tense_for = self._tense_for + dt if (f.tension or 0) > c.tense_level else max(0.0, self._tense_for - 2 * dt)
        self._parked_for = self._parked_for + dt if f.speed < 1 else 0.0
        alert = f.face and self.attention.zone in ("road", "mirror", "dash") and not self.eyes.closed
        self._ok_for = self._ok_for + dt if alert else 0.0

    # -- which state --------------------------------------------------------
    def _decide(self, f: Frame) -> tuple[str, str]:
        c, eyes, att = self.cfg, self.eyes, self.attention
        moving = f.speed >= c.closure_min_speed
        shut, blind = eyes.closed_for, eyes.closed_for * f.speed / 3.6

        if self._takeover:
            if self._ok_for >= 3:
                self._takeover, self._alarm_at, self._warned_at = False, None, None
            else:
                return "takeover", ("Stopped with hazards on. Help message ready." if f.speed < 1
                                    else "No response, so the car is stopping in its lane.")
        if self._parked_for > 3:
            self._warned_at = self._alarm_at = None
            if self._parked_for > c.nap_minutes * 60:
                self.stop_advised = False
            return "parked", ("Nap away. I'll wake you after 15 minutes." if shut > 5 else
                              "Nap for 15 minutes before you drive on. Coffee first if you have it." if self.stop_advised else
                              "Not moving, so alerts are off.")

        # 1. Nobody driving: eyes shut too long, a warning ignored, or a slump out of view.
        ignored = self._warned_at is not None and att.away_for > 0 and f.t - self._warned_at >= c.no_return_s
        slumped = (self._slumped and self._lost_for > 1.0) or self._slump_for >= 1.5
        if moving and (shut >= c.asleep_s or ignored or slumped):
            if self._alarm_at is None:
                self._alarm_at = f.t
            left = c.takeover_countdown_s - (f.t - self._alarm_at)
            if left <= 0:
                self._takeover = True
                return "takeover", "No response, so the car is stopping in its lane."
            if shut >= c.unresponsive_s or ignored or slumped:
                what = (f"Eyes shut {shut:.0f} s" if shut >= c.asleep_s else
                        "Slumped in the seat" if slumped else f"Warning ignored, eyes off the road {att.away_for:.0f} s")
                return "unresponsive", f"{what}. Car stops itself in {left:.0f} s."
            return "asleep", f"Eyes shut {shut:.1f} s, {blind:.0f} m driven blind."
        if self._ok_for > 0.3:
            self._alarm_at = None
        if att.away_for == 0:
            self._warned_at = None

        # 2. Microsleep.
        if moving and shut >= c.microsleep_s:
            return "microsleep", f"Eyes shut {shut:.1f} s, {blind:.0f} m driven blind."
        if self.state in ("microsleep", "asleep", "unresponsive") and self._ok_for < c.calm_hold_s:
            return self.state, self.reason

        # 3. Phone and looking away.
        if moving and self._phone_for >= c.phone_confirm_s:
            return "phone", f"Phone in hand at {f.speed:.0f} km/h."
        if f.speed >= c.distraction_min_speed and att.away_for > 0:
            limit = c.away_fast_s if f.speed >= c.fast_speed else c.away_slow_s
            if att.away_for >= limit:
                return "distracted", f"Eyes off the road {att.away_for:.1f} s. The limit at {f.speed:.0f} km/h is {limit:g} s."
            if att.away_total >= c.vats_total_s:
                return "distracted", f"{att.away_total:.0f} of the last 30 seconds spent looking away."
            if att.buffer <= 0:
                return "away", f"Look-away budget used up ({att.away_for:.1f} s)."
        if self.state in ("away", "distracted", "phone") and self._ok_for < 0.6:
            return self.state, self.reason

        # 4. Can the driver be seen at all?
        if moving and self._lost_for >= c.lost_face_s:
            return "unseen", "No face in view. Alerts for sleep and distraction are paused."

        # 5. Fatigue.
        s = self.fatigue.score
        high = s >= c.drowsy_high - (8 if self.state == "drowsy" else 0)
        if self.stop_advised or high:
            n = len(self.microsleeps)
            why = (f"You fell asleep {'once' if n == 1 else f'{n} times'} in the last 10 minutes." if n else
                   f"Drowsiness {s:.0f} of 100: {', '.join(self.fatigue.why()) or 'recent microsleep'}.")
            return "drowsy", why
        if s >= c.drowsy_early - (8 if self.state == "tired" else 0):
            eta = f" At this rate, too tired in about {self.fatigue.eta_min} min." if self.fatigue.eta_min else ""
            return "tired", f"Drowsiness {s:.0f} of 100: {', '.join(self.fatigue.why())}.{eta}"

        # 6. Things worth knowing.
        if eyes.hidden_for >= c.eyes_hidden_s:
            return "eyes_hidden", "Sunglasses or glare. Judging by head movement only."
        if self._tense_for >= c.tense_s or (self.state == "tense" and self._tense_for > 0):
            return "tense", "Your face has been tense for a while."
        if not self.base.ready:
            return "calibrating", "Learning your normal eyes and head position."
        return "attentive", ""

    # -- what to do about it ------------------------------------------------
    def _respond(self, state: str, reason: str, f: Frame) -> dict:
        new = state != self.state
        level = LEVEL[state]
        if new:
            if self.state in ("away", "distracted") and level == 0:
                self.styles.recovered(f.t)
            if level:
                self._log(state, level, reason)
            self.since = f.t
        elif level and self.events and self.events[-1]["kind"] == state:
            self.events[-1]["reason"] = reason      # the log ends up with the full length, not the first second
        self.state, self.reason = state, reason

        slow = state in ("takeover", "unresponsive")
        sleepy = state in ("tired", "drowsy", "microsleep", "asleep") or self.fatigue.score >= self.cfg.drowsy_early
        self.car.update(
            hazards=state in ("takeover", "unresponsive", "asleep"), slow=state == "takeover",
            keep_lane=slow or level == 3 or state in ("distracted", "phone"),
            cool_air=sleepy and f.speed >= 1,
            # Soothing audio is for stress. Playing it to a sleepy driver is how v1 made things worse.
            calm_audio=state == "tense" and not sleepy,
            help_message=state == "takeover" and f.speed < 1)

        out = dict(say=None, sound=None, seat=False)
        if self._parked_for > self.cfg.nap_minutes * 60 and self.eyes.closed and not self._nap_told:
            self._nap_told = True
            return dict(say=SAY[self.lang]["nap_over"], sound="chime", seat=False)
        if state not in REPEAT:
            return out
        due = f.t - self._last_said.get(state, -1e9) >= REPEAT[state]
        # A new spell of the same thing speaks again at once, unless it is only advice.
        if not (due or (new and level >= 2 and state not in ("drowsy", "unseen"))):
            return out
        if level <= 2 and state != "phone" and f.t < self._quiet_until:
            return out
        if state == "away":
            # Past the budget the sign still changes, but the car stops chirping about it.
            if len(self.nudges) >= self.cfg.nudge_budget:
                return out
            self.nudges.add(f.t)
        self._last_said[state] = f.t
        if state == "distracted" and self._warned_at is None:
            self._warned_at = f.t
        line = SAY[self.lang][state]
        if state == "away":
            style = self.styles.choose(f.t)
            return dict(say=line if style == "voice" else None, sound="chime" if style == "chime" else None, seat=style == "seat")
        sound = {1: "chime", 2: "warn", 3: "alarm", 4: "alarm"}[level]
        return dict(say=line, sound=sound, seat=level >= 2 and state not in ("drowsy", "unseen"))

    def _log(self, kind: str, level: int, reason: str):
        self.events.append(dict(t=round(self.t, 1), kind=kind, level=level, title=HEADLINE.get(kind, "Driver responded"), reason=reason))

    def _snapshot(self, f: Frame, spoken: dict) -> dict:
        e, a = self.eyes, self.attention
        return dict(
            t=round(f.t, 2), state=self.state, level=LEVEL[self.state], headline=HEADLINE[self.state], reason=self.reason,
            speed=round(f.speed, 1), hour=round(f.hour, 3), light=round(f.light, 2),
            face=f.face, open=None if e.openness is None else round(e.openness, 2),
            yaw=round(f.yaw - self.base.yaw, 1), pitch=round(f.pitch - self.base.pitch, 1), roll=round(f.roll, 1),
            gx=round(f.gaze_x, 2), gy=round(f.gaze_y, 2), mouth=round(f.mouth, 2), zone=a.zone, reading=a.reading, phone=f.phone > 0.5,
            tension=None if f.tension is None else round(f.tension, 2),
            budget=round(a.buffer, 2), away=round(a.away_for, 1), away30=round(a.away_total, 1), shut=round(e.closed_for, 2),
            perclos=None if e.perclos is None else round(e.perclos, 3),
            blink=round(e.blink_s, 2), blink_ref=None if self.base.blink_s is None else round(self.base.blink_s, 2),
            blinks=len(e.blinks), yawns=len(self.mouth.yawns), nods=len(self.nods.events), microsleeps=len(self.microsleeps),
            score=round(self.fatigue.score, 1), parts=self.fatigue.parts, eta=self.fatigue.eta_min,
            calib=round(self.base.progress, 2), car=dict(self.car), stop=self.stop_advised or self.state in ("tired", "drowsy"),
            style=self.styles.best(), events=len(self.events), **spoken)
