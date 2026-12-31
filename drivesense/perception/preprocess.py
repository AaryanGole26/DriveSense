"""Image preprocessing shared by training and inference.

v1 equalised the histogram when it built the dataset but not when it ran on the
webcam, so the model never saw at run time what it was trained on. Everything
that turns pixels into model input now lives here and both sides import it.
"""
from __future__ import annotations

import cv2
import numpy as np

EYE_SIZE = 32
FACE_SIZE = 48


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def eye_input(crop: np.ndarray) -> np.ndarray:
    """Eye crop (any size, gray or BGR) -> uint8 32x32, contrast-normalised.

    The stretch is what lets one model cover infrared and ordinary webcams: it
    removes overall brightness and keeps shape. The floor on the range stops a
    flat, almost black crop from being stretched into pure sensor noise.
    """
    g = cv2.resize(to_gray(crop), (EYE_SIZE, EYE_SIZE), interpolation=cv2.INTER_AREA)
    g = g.astype(np.float32)
    lo, hi = np.percentile(g, (2, 98))
    g = (g - lo) / max(hi - lo, 24.0)
    return (np.clip(g, 0, 1) * 255).astype(np.uint8)


def face_input(crop: np.ndarray) -> np.ndarray:
    """Face crop -> uint8 48x48, equalised exactly as legacy/prepare_dataset.py did."""
    g = cv2.resize(to_gray(crop), (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(g)


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
