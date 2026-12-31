"""Camera image in, engine Frame out. The image is dropped as soon as it is measured."""
from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from ..signals import Frame
from . import geometry as g
from .classifiers import TFLiteClassifier
from .preprocess import eye_input, face_input

MODELS = Path(__file__).resolve().parents[2] / "models"


def _load(name):
    path = MODELS / name
    return TFLiteClassifier(path) if path.exists() else None


class Perception:
    def __init__(self, phone: bool = True, landmarker=None):
        from .landmarks import PhoneDetector, make_landmarker
        self.landmarks = landmarker or make_landmarker()
        self.eye_model, self.face_model = _load("eye_state_int8.tflite"), _load("expression_int8.tflite") or _load("distress_model.tflite")
        self.phone, self.notes = None, []
        if phone:
            try:
                self.phone = PhoneDetector()
            except Exception as e:  # optional: everything else works without it
                self.notes.append(f"Phone detection is off: {e}")
        self._centre = None
        self._n, self._phone_p, self._tension = 0, 0.0, None
        self._ms = deque(maxlen=60)
        self.sketch: dict | None = None

    def _driver(self, faces):
        """Follow one person. Start with the biggest face, then stick with whoever is nearest to them."""
        if not faces:
            return None
        width = lambda f: float(f[:, 0].max() - f[:, 0].min())
        if self._centre is None:
            i = max(range(len(faces)), key=lambda k: width(faces[k]))
        else:
            i = min(range(len(faces)), key=lambda k: np.linalg.norm(faces[k][:, :2].mean(0) - self._centre))
            if np.linalg.norm(faces[i][:, :2].mean(0) - self._centre) > 0.35:
                return None      # that is somebody else
        self._centre = faces[i][:, :2].mean(0)
        return i

    def __call__(self, bgr: np.ndarray, t: float, speed: float, hour: float) -> Frame:
        start = time.perf_counter()
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)     # full size: eyes are small, keep every pixel
        small = cv2.resize(bgr, (960, int(h * 960 / w)), interpolation=cv2.INTER_AREA) if w > 960 else bgr
        faces = self.landmarks(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), int(t * 1000))
        self._n += 1
        if self.phone and self._n % 6 == 0:
            self._phone_p = 0.5 * self._phone_p + 0.5 * self.phone(small) if self._phone_p < 0.9 else self.phone(small)
        light = float(gray.mean()) / 255
        i = self._driver(faces)
        if i is None:
            self.sketch = None
            self._ms.append(time.perf_counter() - start)
            return Frame(t=t, face=False, speed=speed, hour=hour, light=light, phone=self._phone_p)

        p = faces[i] * np.array([w, h, w], np.float32)     # pixels, with depth on the same scale as x
        yaw, pitch, roll = g.head_pose(p)
        gx, gy = g.iris_offset(p)
        # Turned heads hide one eye, so only the nearer one is trusted.
        use = [g.RIGHT_EYE] if yaw < -25 else [g.LEFT_EYE] if yaw > 25 else [g.RIGHT_EYE, g.LEFT_EYE]
        ear = float(np.mean([g.eye_ratio(p, e) for e in use]))
        p_open = None
        if self.eye_model:
            crops = [c for c in (g.eye_crop(gray, p, e) for e in use) if c is not None and c.size]
            if crops:
                p_open = float(np.mean([self.eye_model(eye_input(c)) for c in crops]))
        ear, p_open = self._visible(gray, p, use, ear, p_open)
        if self.face_model and self._n % 5 == 0:
            x0, y0, x1, y1 = g.face_box(p, bgr.shape)
            if x1 - x0 > 40:
                v = self.face_model(face_input(gray[y0:y1, x0:x1]))
                self._tension = v if self._tension is None else 0.9 * self._tension + 0.1 * v
        self.sketch = {k: [[round(float(faces[i][j, 0]), 3), round(float(faces[i][j, 1]), 3)] for j in ids] for k, ids in g.SKETCH.items()}
        self._ms.append(time.perf_counter() - start)
        return Frame(t=t, face=True, ear=ear, p_open=p_open, mouth=g.mouth_ratio(p), yaw=yaw, pitch=pitch, roll=roll,
                     gaze_x=gx, gaze_y=gy, phone=self._phone_p, tension=self._tension, speed=speed, hour=hour, light=light)

    @staticmethod
    def _visible(gray, p, use, ear, p_open):
        """Landmarks are drawn on sunglasses too, as if there were eyes there. A lens is much darker
        than the skin around it and nearly flat, so refuse to report an eye that looks like that."""
        cheek = gray[int(max(0, p[50, 1] - 6)):int(p[50, 1] + 6), int(max(0, p[50, 0] - 6)):int(p[50, 0] + 6)]
        crops = [c for c in (g.eye_crop(gray, p, e) for e in use) if c is not None and c.size]
        if crops and cheek.size:
            eye = np.concatenate([c.ravel() for c in crops])
            if np.percentile(eye, 90) < 0.45 * cheek.mean() and cheek.mean() > 30:
                return None, None
        return ear, p_open

    def close(self):
        for m in (self.landmarks, self.phone):
            if m and hasattr(m, "close"):
                m.close()

    @property
    def fps(self) -> float:
        return 1 / (sum(self._ms) / len(self._ms)) if self._ms else 0.0
