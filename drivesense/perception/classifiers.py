"""Small TFLite classifiers. Runs on ai-edge-litert so the car does not need TensorFlow."""
from __future__ import annotations

import numpy as np


def _interpreter(model):
    kw = {"model_content": model} if isinstance(model, (bytes, bytearray)) else {"model_path": str(model)}
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        # Full TensorFlow works too. It has to be reached through `tf.lite`: importing the name
        # straight from `tensorflow.lite` fails on current versions.
        try:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
        except (ImportError, AttributeError):
            raise RuntimeError("The eye model needs ai-edge-litert, which this Python does not have. "
                               "Run: python -m pip install ai-edge-litert") from None
    return Interpreter(num_threads=1, **kw)


class TFLiteClassifier:
    """One uint8 grayscale image in, one probability out. Handles quantised and float models."""

    def __init__(self, model):
        self._it = _interpreter(model)
        self._it.allocate_tensors()
        self._in, self._out = self._it.get_input_details()[0], self._it.get_output_details()[0]
        self.size = int(self._in["shape"][1])

    def __call__(self, gray: np.ndarray) -> float:
        x = gray.reshape(1, self.size, self.size, 1)
        scale, zero = self._in["quantization"]
        if self._in["dtype"] == np.uint8:
            # scale 1/255 means "0..1 image", scale 1 means "0..255 image": both take raw pixels
            x = x.astype(np.uint8) if zero == 0 else np.clip(x + zero, 0, 255).astype(np.uint8)
        else:
            x = x.astype(np.float32)
        self._it.set_tensor(self._in["index"], x)
        self._it.invoke()
        v = float(self._it.get_tensor(self._out["index"]).ravel()[0])
        s, z = self._out["quantization"]
        return (v - z) * s if s else v
