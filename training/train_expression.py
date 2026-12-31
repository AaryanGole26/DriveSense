"""Train the tension model on FER-2013, streamed from Hugging Face.

    pip install -r requirements-train.txt
    python -m training.train_expression

Replaces v1's distress model, which was taught that sleepy, angry, scared and sad are the
same thing. Here "tense" is angry, scared or disgusted; "calm" is neutral or happy. Sad and
surprised are left out: they say little about driving. Drowsiness is the engine's job.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np

from drivesense.perception.preprocess import FACE_SIZE, face_input
from training.train_eye_state import scores, to_int8

NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]     # order used by the dataset
TENSE, CALM = {"angry", "disgust", "fear"}, {"happy", "neutral"}


def load(split, limit=None, stream=None):
    if stream is None:
        from training.datasets import stream
    x, y = [], []
    for img, label in stream("fer2013", split, limit):
        name = NAMES[int(label)]
        if name in TENSE or name in CALM:
            x.append(face_input(np.asarray(img, np.uint8)))
            y.append(name in TENSE)
    return np.stack(x), np.array(y, np.float32)


def build():
    from tensorflow import keras
    L = keras.layers
    inp = keras.Input((FACE_SIZE, FACE_SIZE, 1))
    x = L.Rescaling(1 / 255.0)(inp)
    for f in (32, 64, 96, 128):
        for _ in range(2):
            x = L.ReLU()(L.BatchNormalization()(L.Conv2D(f, 3, padding="same", use_bias=False)(x)))
        x = L.Dropout(0.2)(L.MaxPooling2D()(x))
    x = L.Dropout(0.4)(L.GlobalAveragePooling2D()(x))
    return keras.Model(inp, L.Dense(1, activation="sigmoid")(x))


def main():
    from tensorflow import keras
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--limit", type=int, help="use only this many rows, for a quick try")
    ap.add_argument("--out", type=Path, default=Path("models"))
    a = ap.parse_args()
    (x, y), (vx, vy), (tx, ty) = (load(s, a.limit) for s in ("train", "validation", "test"))
    print(f"train {len(x)}  validation {len(vx)}  test {len(tx)}  tense share {y.mean():.2f}")
    aug = keras.Sequential([keras.layers.RandomFlip("horizontal"), keras.layers.RandomRotation(0.05),
                            keras.layers.RandomTranslation(0.08, 0.08), keras.layers.RandomZoom(0.1)])
    inp = keras.Input((FACE_SIZE, FACE_SIZE, 1))
    core = build()
    model = keras.Model(inp, core(aug(inp)))
    model.compile(keras.optimizers.AdamW(1e-3), "binary_crossentropy", metrics=["accuracy"])
    n = np.array([(y == 0).sum(), (y == 1).sum()])
    model.fit(x[..., None], y, 128, a.epochs, validation_data=(vx[..., None], vy), class_weight={0: len(y) / 2 / n[0], 1: len(y) / 2 / n[1]},
              callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=5, restore_best_weights=True),
                         keras.callbacks.ReduceLROnPlateau("val_loss", patience=2)], verbose=2)
    report = scores(ty, core.predict(tx[..., None], verbose=0)[:, 0])
    a.out.mkdir(exist_ok=True)
    (a.out / "expression_int8.tflite").write_bytes(to_int8(core, x[:300]))
    (a.out / "expression_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
