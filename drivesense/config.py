"""Every threshold in one place, with where it comes from.

[NCAP] Euro NCAP Safe Driving, Driver Engagement protocol v1.2 (July 2026)
[ADDW] EU Regulation 2023/2590, advanced driver distraction warning
[AttenD] Kircher & Ahlstrom's attention-buffer model of glance behaviour
[ours] an engineering choice made for this project; tune it with real drives
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # --- eyes ---
    close_below: float = 0.35        # [ours] openness 0..1, relative to this driver's own open eye; checked on real frames
    reopen_above: float = 0.45       # [ours] hysteresis so lids hovering at the line do not flicker
    close_below_reading: float = 0.08  # [ours] lids drop when reading a lap; demand a real closure there
    long_blink_s: float = 0.5        # [ours] longer than an ordinary blink
    microsleep_s: float = 1.0        # [NCAP] microsleep is an eye closure of 1-2 s
    asleep_s: float = 3.0            # [NCAP] sleep is a continued closure of 3 s or more
    unresponsive_s: float = 6.0      # [NCAP] eyes closed for 6 s or more
    closure_min_speed: float = 5.0   # [ours] NCAP says 20 km/h; a crawling jam still rear-ends people
    perclos_window_s: float = 60.0

    # --- looking away ---
    road_yaw: float = 14.0           # [ours] degrees either side of straight ahead
    shoulder_yaw: float = 55.0
    dash_pitch: float = -11.0
    down_pitch: float = -18.0
    buffer_s: float = 2.0            # [AttenD] seconds of look-away budget
    buffer_latency_s: float = 0.1    # [AttenD] delay before the budget refills
    mirror_grace_s: float = 1.0      # [AttenD] mirrors and speedometer are free for the first second
    distraction_min_speed: float = 20.0  # [ADDW][NCAP]
    away_fast_s: float = 3.5         # [ADDW] at 50 km/h and above
    away_slow_s: float = 6.0         # [ADDW] from 20 to 50 km/h
    fast_speed: float = 50.0         # [ADDW]
    vats_total_s: float = 10.0       # [NCAP] 10 s away in total ...
    vats_window_s: float = 30.0      # [NCAP] ... within any 30 s
    no_return_s: float = 3.0         # [NCAP] gaze not back 3 s after the warning: unresponsive
    phone_confirm_s: float = 0.8     # [ours]

    # --- fatigue ---
    yawn_mouth: float = 0.55         # [ours] mouth height / width
    yawn_s: float = 1.6              # [ours] speech and singing never hold the mouth this long
    nod_drop_deg: float = 14.0       # [ours]
    drowsy_early: float = 40.0       # [ours] 0..100 score
    drowsy_high: float = 60.0        # [ours]

    # --- comfort only ---
    tense_level: float = 0.62        # [ours]
    tense_s: float = 12.0            # [ours]

    # --- camera ---
    lost_face_s: float = 2.0         # [ours]
    eyes_hidden_s: float = 5.0       # [ours]
    settle_s: float = 5.0            # [ours] no alerts before this; NCAP allows a minute
    calibration_s: float = 20.0      # [ours] NCAP allows up to a minute before monitoring starts

    # --- response ---
    takeover_countdown_s: float = 5.0  # [NCAP] emergency function no later than 5 s after the warning phase
    calm_hold_s: float = 2.0         # [NCAP] support stays 2 s after the state ends
    nudge_budget: int = 4            # [ours] gentle nudges allowed per 10 minutes
    nap_minutes: float = 15.0        # Reyner & Horne 1997: under 15 min, with caffeine

    right_hand_drive: bool = True    # India, UK, Japan, Australia...
