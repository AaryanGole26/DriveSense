"""Real datasets, and code that fetches them.

    python -m training.datasets                    list what is available
    python -m training.datasets fetch mrl          84,898 eye images, no account needed
    python -m training.datasets peek fer2013       stream a few rows from Hugging Face

Hugging Face sets are streamed with the `datasets` library, so you can look at one, or
train on part of it, without downloading gigabytes.
"""
from __future__ import annotations

import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

DATA = Path("dataset")


@dataclass(frozen=True)
class Source:
    name: str
    where: str              # direct | hf | kaggle | request
    ref: str
    size: str
    teaches: str
    caution: str
    image: str = "image"
    label: str = "label"


SOURCES = {
    "mrl": Source("MRL Eye Dataset", "direct", "http://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip",
                  "84,898 infrared eye crops, 37 people", "eyes open or shut (trains models/eye_state_int8.tflite)",
                  "Several people appear almost only in one state: split by person. Page states no licence; cite Fusek 2018."),
    "fer2013": Source("FER-2013", "hf", "abhilash88/fer2013-enhanced", "35.9K faces, 7 expressions",
                      "facial tension (trains models/expression_int8.tflite)",
                      "Posed web photos with noisy labels. An expression is not a feeling: use for comfort, never for safety.", label="emotion"),
    "yawning": Source("Yawning people", "hf", "c3rl/yawning-people", "10.0K faces, 3.6 GB, MIT", "yawning or not",
                      "Stills, so it cannot separate a yawn from a shout. The engine uses duration for that."),
    "drowsy-frames": Source("Driver Drowsiness Dataset", "hf", "akahana/Driver-Drowsiness-Dataset", "41.8K faces, 2.7 GB",
                            "whole-face drowsy or not", "Video frames with a ready-made split and no person ids, so test scores can be inflated."),
    "eyes-large": Source("Open and closed eyes", "hf", "MichalMlodawski/closed-open-eyes", "126.6K images, 4.3 GB, ODC-BY",
                         "a second opinion on eye state", "Tagged AI-generated. Good for extra training data, not for testing.", image="Image_data", label="Label"),
    "dms-boxes": Source("Synthetic driver monitoring", "hf", "anywaylabs/synthetic-driver-monitoring-detection",
                        "1.4K cabin scenes, 2.1 GB, CC BY 4.0", "boxes for phone and other cabin objects", "Synthetic. Fine-tune on it, then test on real video.", label="objects"),
    "statefarm": Source("State Farm Distracted Driver", "kaggle", "state-farm-distracted-driver-detection",
                        "22,424 labelled images, 10 classes", "texting, calling, reaching, drinking", "Side camera. Needs a Kaggle account and accepting the competition rules."),
    "rldd": Source("UTA Real-Life Drowsiness", "request", "https://sites.google.com/view/utarldd/home", "30 hours of video, 60 people",
                   "the best public set for fitting the fatigue weights: alert, low vigilance, drowsy", "Large. Read the terms on its page first."),
}


def fetch_mrl(dest: Path = DATA / "mrl") -> Path:
    if any(dest.rglob("s0*.png")):
        print(f"Already in {dest}")
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "mrl.zip"
    print("Downloading the MRL Eye Dataset...")
    urllib.request.urlretrieve(SOURCES["mrl"].ref, archive,
                               lambda n, b, t: print(f"\r{min(n * b, t) / 1e6:6.0f} of {t / 1e6:.0f} MB", end="") if t > 0 else None)
    print()
    root = dest.resolve()
    with zipfile.ZipFile(archive) as z:
        for m in z.infolist():
            if not (root / m.filename).resolve().is_relative_to(root):
                raise SystemExit(f"Refusing to unpack {m.filename!r}: it points outside {dest}")
        z.extractall(dest)
    archive.unlink()
    print(f"{sum(1 for _ in dest.rglob('s0*.png'))} images in {dest}")
    return dest


def fetch_kaggle(key: str) -> Path:
    import kagglehub      # pip install kagglehub, then sign in with kagglehub.login()
    return Path(kagglehub.competition_download(SOURCES[key].ref))


def stream(key: str, split: str = "train", limit: int | None = None):
    """Yield (image, label) from a Hugging Face set, one at a time."""
    from datasets import load_dataset
    s = SOURCES[key]
    if s.where != "hf":
        raise SystemExit(f"{s.name} is not on Hugging Face. See: python -m training.datasets")
    rows = load_dataset(s.ref, split=split, streaming=True)
    for i, row in enumerate(rows):
        if limit is not None and i >= limit:
            return
        yield row[s.image], row[s.label]


def main(argv):
    if len(argv) == 2 and argv[1] in SOURCES:
        cmd, key = argv
        s = SOURCES[key]
        if cmd == "fetch" and key == "mrl":
            fetch_mrl()
        elif cmd == "fetch" and s.where == "kaggle":
            print(fetch_kaggle(key))
        elif cmd == "peek" and s.where == "hf":
            for img, label in stream(key, limit=5):
                print(label, getattr(img, "size", type(img).__name__))
        else:
            print(f"{s.name}: {s.where}, {s.ref}")
        return
    for k, s in SOURCES.items():
        print(f"{k:14s} {s.name} [{s.where}]\n{'':14s} {s.size}\n{'':14s} teaches: {s.teaches}\n{'':14s} careful: {s.caution}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
