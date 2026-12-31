"""Turn models/eye_state_int8.tflite into something 60 lines of JavaScript can run.

    python -m training.export_web_model      # needs TensorFlow; writes drivesense/web/live/eye.json

The weights are the same ones. Only the rounding between layers goes, since the
browser works in floats.
"""
import base64
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KEEP = {"CONV_2D": "conv", "DEPTHWISE_CONV_2D": "depthwise", "FULLY_CONNECTED": "dense", "AVERAGE_POOL_2D": "pool"}


def main():
    import tensorflow as tf
    it = tf.lite.Interpreter(str(ROOT / "models/eye_state_int8.tflite"),
                             experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    it.allocate_tensors()
    info = {t["index"]: t for t in it.get_tensor_details()}

    def real(i):
        q = info[i]["quantization_parameters"]
        v, s, z = it.get_tensor(i).astype(np.float32), q["scales"], q["zero_points"]
        shape = [1] * v.ndim
        if len(s) > 1:
            shape[q["quantized_dimension"]] = -1
        return (v - z.reshape(shape)) * s.reshape(shape)

    layers, blob = [], []
    for op in it._get_ops_details():
        kind = KEEP.get(op["op_name"])
        if not kind:
            continue
        src, dst = info[op["inputs"][0]]["shape"], info[op["outputs"][0]]["shape"]
        layer = dict(kind=kind, out=int(dst[-1]))
        if kind in ("conv", "depthwise"):
            layer["stride"] = int(round(src[1] / dst[1]))
        if kind != "pool":
            w, b = real(op["inputs"][1]), real(op["inputs"][2])
            layer |= dict(size=int(w.shape[1]) if w.ndim == 4 else 0, weights=int(w.size))
            blob += [w.ravel(), b.ravel()]
        layers.append(layer)
    data = np.concatenate(blob).astype("<f4")
    out = ROOT / "drivesense/web/live/eye.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(layers=layers, data=base64.b64encode(data.tobytes()).decode())))
    print(layers, len(data), "numbers", out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
