"""Train the open/closed eye model on the MRL Eye Dataset (84,898 images, 37 people).

    python -m training.train_eye_state --data dataset/mrl

Split is by PERSON. In MRL some people were photographed almost only with their
eyes closed and others almost only open, so a random split lets the network score
well by recognising who it is looking at. --leak-check trains the same network on
a random split so you can see the size of that illusion for yourself.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import cv2
import numpy as np

from drivesense.perception.preprocess import EYE_SIZE, eye_input

FIELDS = ("subject", "image", "gender", "glasses", "open", "reflections", "good_light", "sensor")


def load_mrl(root: Path, cache: Path):
    """Read every image once and cache it. Labels come from the file names."""
    if cache.exists():
        z = np.load(cache)
        return z["x"], z["meta"]
    files = sorted(p for p in root.rglob("s0*.png"))
    if not files:
        raise SystemExit(f"No MRL images under {root}. Run: python -m training.datasets fetch mrl")
    x = np.empty((len(files), EYE_SIZE, EYE_SIZE), np.uint8)
    meta = np.empty((len(files), len(FIELDS)), np.int32)
    for i, f in enumerate(files):
        x[i] = eye_input(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE))
        parts = f.stem.split("_")
        meta[i] = [int(parts[0][1:])] + [int(v) for v in parts[1:]]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, x=x, meta=meta)
    return x, meta


def split_by_person(meta, seed=7, n_val=5, n_test=9):
    """Hold out whole people. Test people need at least 100 images of each state,
    otherwise their score says nothing."""
    people = np.unique(meta[:, 0])
    usable = [p for p in people if min(((meta[:, 0] == p) & (meta[:, 4] == s)).sum() for s in (0, 1)) >= 100]
    rng = np.random.default_rng(seed)
    pick = rng.permutation(usable)
    test, val = set(pick[:n_test]), set(pick[n_test:n_test + n_val])
    s = meta[:, 0]
    return (~np.isin(s, list(test | val)), np.isin(s, list(val)), np.isin(s, list(test)), sorted(map(int, test)))


def build_model():
    from tensorflow import keras
    L = keras.layers

    def block(x, f, stride=1):
        x = L.SeparableConv2D(f, 3, strides=stride, padding="same", use_bias=False)(x)
        x = L.BatchNormalization()(x)
        return L.ReLU()(x)

    inp = keras.Input((EYE_SIZE, EYE_SIZE, 1), name="eye")
    x = L.Rescaling(1 / 255.0)(inp)
    x = L.Conv2D(16, 3, padding="same", use_bias=False)(x)
    x = L.BatchNormalization()(x)
    x = L.ReLU()(x)
    x = block(x, 32, 2)
    x = block(x, 32)
    x = block(x, 64, 2)
    x = block(x, 64)
    x = block(x, 96, 2)
    x = L.Flatten()(L.AveragePooling2D(2)(x))
    x = L.Dropout(0.35)(x)
    return keras.Model(inp, L.Dense(1, activation="sigmoid", name="p_open")(x), name="eye_state")


def augment(img, label, weight):
    import tensorflow as tf
    x = tf.cast(img, tf.float32)[None]
    # shift, zoom and small rotation: landmark crops are never perfectly centred
    a = tf.random.uniform([], -0.22, 0.22)
    z = tf.random.uniform([], 0.82, 1.2)
    c = (EYE_SIZE - 1) / 2
    dx, dy = tf.random.uniform([], -3.0, 3.0), tf.random.uniform([], -3.0, 3.0)
    ca, sa = tf.cos(a) * z, tf.sin(a) * z
    t = tf.stack([ca, -sa, c - ca * c + sa * c + dx, sa, ca, c - sa * c - ca * c + dy, 0.0, 0.0])[None]
    x = tf.raw_ops.ImageProjectiveTransformV3(images=x, transforms=t, output_shape=[EYE_SIZE, EYE_SIZE],
                                              fill_value=0.0, interpolation="BILINEAR", fill_mode="NEAREST")[0]
    x = tf.image.random_flip_left_right(x)
    x = tf.image.random_contrast(x, 0.6, 1.4) + tf.random.uniform([], -25, 25)
    # half the time throw away resolution, which is what a cheap webcam does
    s = tf.random.uniform([], 12, EYE_SIZE, tf.int32)
    low = tf.image.resize(tf.image.resize(x, tf.stack([s, s]), antialias=True), [EYE_SIZE, EYE_SIZE])
    x = tf.where(tf.random.uniform([]) < 0.5, low, x)
    x += tf.random.normal(tf.shape(x), stddev=tf.random.uniform([], 0, 9))
    return tf.reshape(tf.clip_by_value(x, 0, 255), (EYE_SIZE, EYE_SIZE, 1)), label, weight


def fit(x, meta, tr, va, epochs, seed=7):
    import tensorflow as tf
    from tensorflow import keras
    keras.utils.set_random_seed(seed)
    y = meta[:, 4].astype(np.float32)
    # Every (person, state) pair gets equal say up to a cap, so the two people who
    # make up a quarter of the data do not decide what an eye looks like.
    w = np.zeros(len(y), np.float32)
    for p in np.unique(meta[tr, 0]):
        for s in (0, 1):
            m = tr & (meta[:, 0] == p) & (y == s)
            if m.any():
                w[m] = min(1.0, 600 / m.sum())
    for s in (0, 1):
        m = tr & (y == s)
        w[m] *= 0.5 / w[m].sum()
    w *= tr.sum()
    AUTO = tf.data.AUTOTUNE
    ds = (tf.data.Dataset.from_tensor_slices((x[tr][..., None], y[tr], w[tr]))
          .shuffle(int(tr.sum()), seed=seed).map(augment, AUTO).batch(256).prefetch(AUTO))
    model = build_model()
    steps = int(np.ceil(tr.sum() / 256)) * epochs
    model.compile(keras.optimizers.AdamW(keras.optimizers.schedules.CosineDecay(3e-3, steps), weight_decay=1e-3),
                  keras.losses.BinaryCrossentropy(label_smoothing=0.03), weighted_metrics=["accuracy"])
    vx, vy = x[va][..., None], y[va]
    best = (-1, None)
    for e in range(epochs):
        h = model.fit(ds, epochs=1, verbose=0)
        m = scores(vy, model.predict(vx, batch_size=2048, verbose=0)[:, 0])
        print(f"epoch {e + 1:2d}  loss {h.history['loss'][0]:.4f}  val balanced-acc {m['balanced_accuracy']:.4f}  auc {m['auc']:.4f}", flush=True)
        if m["balanced_accuracy"] > best[0]:
            best = (m["balanced_accuracy"], model.get_weights())
    model.set_weights(best[1])
    return model


def scores(y, p, thr=0.5):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).astype(int)
    pred = p >= thr
    closed, opened = y == 0, y == 1
    r_closed = float((~pred[closed]).mean()) if closed.any() else float("nan")
    r_open = float(pred[opened].mean()) if opened.any() else float("nan")
    return dict(n=int(len(y)), accuracy=float((pred == y).mean()), closed_recall=r_closed, open_recall=r_open,
                balanced_accuracy=(r_closed + r_open) / 2,
                auc=float(roc_auc_score(y, p)) if closed.any() and opened.any() else float("nan"))


def to_int8(model, calib):
    import tensorflow as tf
    c = tf.lite.TFLiteConverter.from_keras_model(model)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = lambda: ([v[None, ..., None].astype(np.float32)] for v in calib)
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.uint8
    c.inference_output_type = tf.float32
    return c.convert()


def run_tflite(blob_or_path, x):
    from drivesense.perception.classifiers import TFLiteClassifier
    clf = TFLiteClassifier(blob_or_path)
    t = time.perf_counter()
    p = np.array([clf(v) for v in x])
    return p, (time.perf_counter() - t) / len(x) * 1000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("dataset/mrl"))
    ap.add_argument("--cache", type=Path, default=Path("dataset/cache/mrl32.npz"))
    ap.add_argument("--out", type=Path, default=Path("models"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--leak-check", action="store_true", help="also train on a random split, for comparison only")
    a = ap.parse_args()

    x, meta = load_mrl(a.data, a.cache)
    y = meta[:, 4]
    tr, va, te, people = split_by_person(meta)
    print(f"{len(x)} images | train {tr.sum()} val {va.sum()} test {te.sum()} | test people {people}", flush=True)
    model = fit(x, meta, tr, va, a.epochs)
    a.out.mkdir(exist_ok=True)

    blob = to_int8(model, x[tr][np.random.default_rng(0).choice(tr.sum(), 400, replace=False)])
    path = a.out / "eye_state_int8.tflite"
    path.write_bytes(blob)
    p, ms = run_tflite(str(path), x[te])
    m, t = meta[te], y[te]
    report = {
        "dataset": "MRL Eye Dataset 2018_01", "split": "person-disjoint", "test_people": people,
        "size_kb": round(len(blob) / 1024, 1), "parameters": int(model.count_params()), "cpu_ms_per_eye": round(ms, 3),
        "test": scores(t, p),
        "slices": {n: scores(t[k], p[k]) for n, k in {
            "no glasses": m[:, 3] == 0, "glasses": m[:, 3] == 1, "good light": m[:, 6] == 1, "bad light": m[:, 6] == 0,
            "strong reflections": m[:, 5] == 2}.items() if k.any()},
        "per_person": {f"s{q:04d}": scores(t[m[:, 0] == q], p[m[:, 0] == q]) for q in people},
    }
    if a.leak_check:
        print("random split, for comparison", flush=True)
        r = np.random.default_rng(7).random(len(x))
        rtr, rva, rte = r < 0.7, (r >= 0.7) & (r < 0.8), r >= 0.8
        rm = fit(x, meta, rtr, rva, a.epochs)
        report["random_split_same_network"] = scores(y[rte], rm.predict(x[rte][..., None], batch_size=2048, verbose=0)[:, 0])
    (a.out / "eye_state_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
