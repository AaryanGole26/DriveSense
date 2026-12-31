"""Face landmarks from MediaPipe, whichever generation of it is installed.

Current releases use the Tasks API and need a model file, fetched once. Releases up to
0.10.x ship the older FaceMesh with its model inside the package and need no download.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np

BUCKET = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "face_landmarker.task": f"{BUCKET}/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "efficientdet_lite0.tflite": f"{BUCKET}/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite",
}


def model_dir() -> Path:
    return Path(os.environ.get("DRIVESENSE_HOME", Path.home() / ".drivesense")) / "models"


def fetch_model(name: str) -> str:
    path = model_dir() / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name} (once)...")
        try:
            with urllib.request.urlopen(MODELS[name], timeout=60) as r, tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                shutil.copyfileobj(r, tmp)
        except OSError as e:
            raise RuntimeError(f"Could not download {name} ({e}). Save it yourself from {MODELS[name]} into {path.parent}") from e
        os.replace(tmp.name, path)   # never leave half a model behind
    return str(path)


class TasksLandmarker:
    def __init__(self):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        import mediapipe as mp
        self._mp = mp
        # Two faces, so a passenger leaning in can be told apart from the driver.
        self._lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=fetch_model("face_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO, num_faces=2))
        self._last = -1

    def __call__(self, rgb: np.ndarray, t_ms: int):
        self._last = max(self._last + 1, t_ms)
        res = self._lm.detect_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), self._last)
        return [np.array([(q.x, q.y, q.z) for q in f], np.float32) for f in res.face_landmarks]

    def close(self):
        self._lm.close()


class MeshLandmarker:
    def __init__(self):
        import mediapipe as mp
        self._lm = mp.solutions.face_mesh.FaceMesh(max_num_faces=2, refine_landmarks=True,
                                                   min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def __call__(self, rgb: np.ndarray, t_ms: int):
        res = self._lm.process(rgb)
        return [np.array([(q.x, q.y, q.z) for q in f.landmark], np.float32) for f in (res.multi_face_landmarks or [])]

    def close(self):
        self._lm.close()


def make_landmarker():
    import mediapipe as mp
    return MeshLandmarker() if hasattr(mp, "solutions") else TasksLandmarker()


class PhoneDetector:
    """COCO already knows what a phone looks like, so this one needs no training."""

    def __init__(self):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        import mediapipe as mp
        self._mp = mp
        self._det = vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=fetch_model("efficientdet_lite0.tflite")),
            category_allowlist=["cell phone"], score_threshold=0.35, max_results=1))

    def __call__(self, bgr: np.ndarray) -> float:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self._det.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        return float(max((d.categories[0].score for d in res.detections), default=0.0))

    def close(self):
        self._det.close()
