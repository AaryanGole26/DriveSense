"""Face measurements from MediaPipe's 478 landmarks. Pure maths, no camera, no model."""
from __future__ import annotations

import math

import numpy as np

# "Right" and "left" are the driver's own.
RIGHT_EYE = (33, 160, 158, 133, 153, 144)
LEFT_EYE = (362, 385, 387, 263, 373, 380)
RIGHT_IRIS, LEFT_IRIS = 468, 473
LIPS_TOP, LIPS_BOTTOM, LIPS_R, LIPS_L = 13, 14, 78, 308
CHEEK_R, CHEEK_L, FOREHEAD, CHIN = 234, 454, 10, 152
# The handful of points the dashboard draws, so it can show a face without showing the face.
OUTLINE = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
           150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
SKETCH = {"face": OUTLINE, "r_eye": (33, 160, 158, 133, 153, 144), "l_eye": (362, 385, 387, 263, 373, 380),
          "r_brow": (70, 63, 105, 66, 107), "l_brow": (336, 296, 334, 293, 300), "nose": (168, 6, 197, 195, 4),
          "lips": (78, 81, 13, 311, 308, 402, 14, 178)}


def eye_ratio(p: np.ndarray, idx) -> float:
    a, b, c, d, e, f = (p[i, :2] for i in idx)
    return float((np.linalg.norm(b - f) + np.linalg.norm(c - e)) / (2 * np.linalg.norm(a - d) + 1e-6))


def mouth_ratio(p: np.ndarray) -> float:
    return float(np.linalg.norm(p[LIPS_TOP, :2] - p[LIPS_BOTTOM, :2]) / (np.linalg.norm(p[LIPS_R, :2] - p[LIPS_L, :2]) + 1e-6))


def head_pose(p: np.ndarray) -> tuple[float, float, float]:
    """Yaw (+ driver's right), pitch (+ up), roll (+ leaning to the driver's left), in degrees.

    Built from the face's own axes. Absolute values carry a few degrees of offset per
    person and camera position, which the baseline removes.
    """
    across = p[CHEEK_L] - p[CHEEK_R]
    down = p[CHIN] - p[FOREHEAD]
    out = np.cross(across, down)           # points into the scene, away from the camera
    out = -out / (np.linalg.norm(out) + 1e-9)
    yaw = math.degrees(math.atan2(-out[0], -out[2]))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -out[1]))))
    roll = math.degrees(math.atan2(across[1], across[0]))
    return yaw, pitch, roll


def iris_offset(p: np.ndarray) -> tuple[float, float]:
    """Where the irises sit between the eye corners. + right and + up, roughly -1..1."""
    if len(p) <= LEFT_IRIS:
        return 0.0, 0.0
    xs, ys = [], []
    for iris, a, b in ((RIGHT_IRIS, 33, 133), (LEFT_IRIS, 362, 263)):
        axis = p[b, :2] - p[a, :2]
        width = np.linalg.norm(axis) + 1e-6
        rel = p[iris, :2] - (p[a, :2] + p[b, :2]) / 2
        xs.append(-float(rel @ axis) / width ** 2)
        ys.append(-float(rel[1] * axis[0] - rel[0] * axis[1]) / width ** 2)
    clip = lambda v: max(-1.0, min(1.0, float(v)))     # plain floats: NumPy's own cannot be sent as JSON
    return clip(3.5 * sum(xs) / 2), clip(3.5 * sum(ys) / 2)


def eye_crop(gray: np.ndarray, p: np.ndarray, idx) -> np.ndarray | None:
    """Square crop around one eye, framed like the MRL images: lid, lashes and a bit of brow."""
    a, d = p[idx[0], :2], p[idx[3], :2]
    cx, cy = (a + d) / 2
    half = np.linalg.norm(a - d) * 0.95
    if half < 6:
        return None
    x0, x1, y0, y1 = int(cx - half), int(cx + half), int(cy - half), int(cy + half)
    h, w = gray.shape[:2]
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None
    return gray[y0:y1, x0:x1]


def face_box(p: np.ndarray, shape, pad=0.08):
    x0, y0 = p[:, 0].min(), p[:, 1].min()
    x1, y1 = p[:, 0].max(), p[:, 1].max()
    w, h = x1 - x0, y1 - y0
    H, W = shape[:2]
    return (max(0, int(x0 - pad * w)), max(0, int(y0 - pad * h)), min(W, int(x1 + pad * w)), min(H, int(y1 + pad * h)))
