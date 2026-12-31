# Datasets

`python -m training.datasets` prints this list with sizes and warnings.

| Key | Dataset | Get it with | Teaches |
|---|---|---|---|
| `mrl` | [MRL Eye](https://mrl.cs.vsb.cz/eyedataset.html), 84,898 images, 37 people | `fetch mrl` | eyes open or shut |
| `fer2013` | [FER-2013](https://huggingface.co/datasets/abhilash88/fer2013-enhanced), 35.9K faces | Hugging Face stream | facial tension |
| `yawning` | [Yawning people](https://huggingface.co/datasets/c3rl/yawning-people), 10.0K | Hugging Face stream | yawning |
| `drowsy-frames` | [Driver Drowsiness Dataset](https://huggingface.co/datasets/akahana/Driver-Drowsiness-Dataset), 41.8K | Hugging Face stream | whole-face drowsiness |
| `eyes-large` | [Open and closed eyes](https://huggingface.co/datasets/MichalMlodawski/closed-open-eyes), 126.6K | Hugging Face stream | extra eye data |
| `dms-boxes` | [Synthetic driver monitoring](https://huggingface.co/datasets/anywaylabs/synthetic-driver-monitoring-detection), 1.4K scenes | Hugging Face stream | phone and cabin objects |
| `statefarm` | [State Farm](https://www.kaggle.com/c/state-farm-distracted-driver-detection), 22,424 | `fetch statefarm`, needs Kaggle sign-in | ten kinds of distraction |
| `rldd` | [UTA-RLDD](https://sites.google.com/view/utarldd/home), 30 hours, 60 people | request form | fatigue over time |

From Python:

```python
from training.datasets import stream
for image, label in stream("yawning", limit=100):
    ...
```

## Rules worth keeping

1. **Split by person.** Frames from one video are near copies. A random split tests memory.
2. **Use one preprocessing function** for training and inference. v1 equalised contrast only in training. `perception/preprocess.py` is now the only place it happens.
3. **Do not merge "drowsy" with "angry" or "sad".** They need opposite responses.
4. **Test on the camera you will use.** The infrared eye model scores 95% on infrared and is unsure on some webcams, which is why the engine calibrates how far to trust it.
5. **Check each licence** before anything commercial. Several of these sets state none.

## The best next step

The fatigue weights in `engine/fatigue.py` are hand-set. UTA-RLDD labels whole videos alert, low-vigilance or drowsy: run the pipeline over it, take the per-minute values of `parts`, and fit a logistic regression with people held out.
