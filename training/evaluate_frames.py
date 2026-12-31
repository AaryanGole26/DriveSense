"""Check the whole eye pipeline on ordinary camera frames sorted into Open/ and Closed/ folders.

    python -m training.evaluate_frames path/to/test_dataset

This is the test that matters for a webcam: the network was trained on infrared
close-ups, and these are whole colour frames that have to go through face landmarks first.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from drivesense.config import Config
from drivesense.engine.baseline import Baseline
from drivesense.perception.pipeline import Perception
from training.train_eye_state import scores


def evaluate(root: Path):
    p, rows, missed = Perception(phone=False), [], 0
    for label, folder in ((1, "Open"), (0, "Closed")):
        for f in sorted((root / folder).glob("*.[jp][pn]*g")):
            img = cv2.imread(str(f))
            p._centre = None
            for _ in range(2):   # the landmark tracker needs a moment to settle on a new still
                fr = p(img, 0.0, 60, 12)
            if not fr.face or fr.ear is None:
                missed += 1
                continue
            rows.append((label, fr))
    y = np.array([r[0] for r in rows])
    base = Baseline(Config())
    opened = [r[1] for r in rows if r[0]]
    # stand in for the 20 s calibration with a few open-eyed frames, then leave those out of the score
    calib = opened[:: max(1, len(opened) // 30)][:30]
    t = 0.0
    while not base.ready:
        for fr in calib:
            t += 0.05
            base.update(fr, 0.05)
    keep = np.array([not any(r[1] is c for c in calib) for r in rows])
    out = {
        "fixed eye-ratio cut-off 0.25": np.array([min(1.0, r[1].ear / 0.5) for r in rows]),
        "eye shape, calibrated": np.array([min(1.0, max(0.0, (r[1].ear / base.ear - .45) / .55)) for r in rows]),
        "network alone": np.array([r[1].p_open or 0.0 for r in rows]),
        "engine (both, calibrated)": np.array([base.openness(r[1]) for r in rows]),
    }
    print(f"{root}: {keep.sum()} frames scored, {missed} without a usable face, network trust {base.net_trust:.2f}")
    for k, v in out.items():
        thr = 0.5 if k.startswith(("fixed", "network")) else Config().close_below
        s = scores(y[keep], v[keep], thr)
        print(f"  {k:30s} balanced {s['balanced_accuracy']:.3f}  closed caught {s['closed_recall']:.3f}  open kept {s['open_recall']:.3f}  auc {s['auc']:.3f}")


if __name__ == "__main__":
    for d in sys.argv[1:]:
        evaluate(Path(d))
