"""The rules that keep someone alive, each checked with plain numbers."""
import pytest

from drivesense.config import Config
from drivesense.engine import Engine
from drivesense.engine.styles import StyleMemory
from drivesense.signals import Frame
from drivesense.simulate import SCENES, run

DT = 0.05


class Drive:
    """Feed the engine by hand. Starts calibrated on an awake driver at 80 km/h."""

    def __init__(self, ear=0.29, speed=80, warm=25):
        self.e, self.t, self.ear, self.speed, self.snap, self.seen, self.said = Engine(styles=StyleMemory(seed=0)), 0.0, ear, speed, None, [], []
        self.go(warm)
        self.seen, self.said = [], []

    def go(self, seconds, shut=False, **kw):
        for _ in range(round(seconds / DT)):
            self.t += DT
            kw.setdefault("speed", self.speed)
            ear = kw.get("ear", self.ear * (0.4 if shut else 1.0))
            p = kw.get("p_open", 0.0 if shut else 0.97)
            f = {k: v for k, v in kw.items() if k not in ("ear", "p_open")}
            self.snap = self.e.step(Frame(t=self.t, ear=ear, p_open=p, **f))
            if not self.seen or self.seen[-1] != self.snap["state"]:
                self.seen.append(self.snap["state"])
            if self.snap["say"] or self.snap["sound"] or self.snap["seat"]:
                self.said.append((round(self.t, 2), self.snap["state"]))
        return self.snap


def test_blinks_are_not_microsleeps():
    d = Drive()
    for _ in range(30):
        d.go(0.2, shut=True); d.go(2.5)
    assert d.seen == ["attentive"] and not d.said


def test_microsleep_alarms_within_a_fifth_of_a_second_of_the_limit():
    d = Drive()
    start = d.t
    d.go(1.2, shut=True)
    assert d.snap["state"] == "microsleep" and d.snap["level"] == 3
    assert d.said[0][0] - start <= Config().microsleep_s + 0.2


def test_sleep_escalates_until_the_car_stops():
    d = Drive()
    d.go(9, shut=True)
    assert [s for s in d.seen if s != "attentive"] == ["microsleep", "asleep", "unresponsive", "takeover"]
    assert d.snap["car"]["slow"] and d.snap["car"]["hazards"]


def test_takeover_is_handed_back_when_the_driver_returns():
    d = Drive()
    d.go(9, shut=True)
    d.go(2); assert d.snap["state"] == "takeover"     # two seconds is not enough
    d.go(2); assert d.snap["state"] != "takeover" and not d.snap["car"]["slow"]


def test_one_microsleep_means_stop_even_if_the_score_is_low():
    d = Drive()
    d.go(1.4, shut=True); d.go(10)
    assert d.snap["state"] == "drowsy" and d.snap["stop"]


def test_shut_eyes_at_a_standstill_are_a_nap():
    d = Drive()
    d.go(5, speed=0); d.said.clear()
    d.go(60, shut=True, speed=0)
    assert d.snap["state"] == "parked" and not d.said


def test_nap_alarm_rings_once_after_fifteen_minutes():
    d = Drive()
    d.go(5, speed=0); d.said.clear()
    d.go(16 * 60, shut=True, speed=0)
    assert len(d.said) == 1


@pytest.mark.parametrize("speed,limit", [(80, 3.5), (35, 6.0)])
def test_look_away_limit_depends_on_speed(speed, limit):
    d = Drive(speed=speed)
    start = d.t
    while d.snap["state"] != "distracted":
        d.go(DT, pitch=-25)
        assert d.t - start < limit + 0.5
    assert d.t - start == pytest.approx(limit, abs=0.2)


def test_reading_and_nodding_off_are_told_apart():
    a = Drive()
    for i in range(12):                      # lids sink along with the gaze, as they do in real life
        a.go(DT, pitch=-2.5 * i, ear=0.29 * (1 - 0.025 * i), p_open=0.9 - 0.04 * i)
    a.go(1.8, pitch=-28, ear=0.29 * 0.68, p_open=0.35)
    assert a.snap["reading"] and "microsleep" not in a.seen
    b = Drive()
    b.go(0.9, shut=True); b.go(1.0, shut=True, pitch=-28)
    assert not b.snap["reading"] and "microsleep" in b.seen


def test_short_glances_add_up():
    d = Drive()
    for _ in range(6):
        d.go(2.2, pitch=-25); d.go(1.5)
    assert "distracted" in d.seen


def test_mirror_checks_are_free():
    d = Drive()
    for _ in range(20):
        d.go(0.9, yaw=35); d.go(2)
    assert d.seen == ["attentive"]


def test_ignoring_the_warning_ends_in_a_stop():
    d = Drive()
    d.go(12, pitch=-25)
    assert d.seen[-3:] == ["distracted", "unresponsive", "takeover"]


def test_narrow_eyes_are_learned():
    d = Drive(ear=0.18)
    d.go(60)
    assert d.seen == ["attentive"]


def test_starting_half_asleep_does_not_become_the_new_normal():
    d = Drive(ear=0.07)
    assert d.e.base.ear >= 0.15


def test_no_alarm_before_the_face_is_known():
    d = Drive(warm=0)
    d.go(4.5, shut=True)
    assert d.seen == ["calibrating"] and not d.said


def test_but_falling_asleep_during_calibration_still_counts():
    d = Drive(warm=0)
    d.go(9); d.go(1.3, shut=True)
    assert d.snap["state"] == "microsleep"


def test_calibration_freezes():
    d = Drive()
    before = d.e.base.ear
    d.go(120, ear=0.2)
    assert d.e.base.ear == before


def test_an_unsure_network_is_not_believed():
    d = Drive(warm=0)
    d.go(25, p_open=0.25)           # says "shut" about eyes that are plainly open
    assert d.e.base.net_trust == 0
    d.seen.clear(); d.go(20, p_open=0.05)
    assert d.seen == ["attentive"]


def test_losing_the_face_asleep_is_not_waking_up():
    d = Drive()
    d.go(1.5, shut=True); d.go(8, face=False)
    assert "takeover" in d.seen


def test_a_blocked_camera_never_stops_the_car():
    d = Drive()
    d.go(60, face=False)
    assert d.snap["state"] == "unseen" and "takeover" not in d.seen


def test_button_stops_the_countdown_but_not_the_safety():
    d = Drive()
    d.go(7, shut=True); d.e.acknowledge()
    d.go(0.5); assert d.snap["state"] != "takeover"
    d.go(1.3, shut=True); assert d.snap["state"] == "microsleep"


def test_calm_audio_is_for_stress_and_never_for_sleepiness():
    d = Drive()
    d.go(20, tension=0.9)
    assert d.snap["state"] == "tense" and d.snap["car"]["calm_audio"] and d.snap["level"] == 1
    d.go(1.4, shut=True, tension=0.9); d.go(20, tension=0.9)
    assert not d.snap["car"]["calm_audio"]


def test_hour_alone_cannot_raise_an_alert():
    d = Drive()
    d.go(300, hour=3.5)
    assert d.seen == ["attentive"] and 5 < d.snap["score"] <= 20


def test_gentle_nudges_run_out():
    d = Drive()
    for _ in range(12):
        d.go(2.3, pitch=-25); d.go(12)
    assert sum(s == "away" for _, s in d.said) == Config().nudge_budget


def test_engine_survives_gaps_and_repeats_in_time():
    d = Drive()
    for t in (d.t, d.t, d.t + 30):
        d.e.step(Frame(t=t, ear=0.29, p_open=1.0))
    assert d.e.eyes.closed_for == 0


def test_style_memory_finds_what_works():
    m, t = StyleMemory(seed=1), 0.0
    for _ in range(80):
        s = m.choose(t)
        m.recovered(t + (0.6 if s == "voice" else 3.0)); t += 30
    assert m.best() == "voice"


@pytest.mark.parametrize("scene", SCENES, ids=lambda s: s.key)
def test_scene(scene):
    seen = {snap["state"] for snap, _ in run(scene)}
    assert set(scene.expect) <= seen and not seen & set(scene.never)
