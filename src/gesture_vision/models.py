"""Downloads the four MediaPipe task models on first run (~37 MB in total)."""

import urllib.request
from pathlib import Path

MODEL_URLS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "efficientdet_lite0.tflite": "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite",
    "efficientnet_lite0.tflite": "https://storage.googleapis.com/mediapipe-models/image_classifier/efficientnet_lite0/float32/1/efficientnet_lite0.tflite",
}


def ensure_models(model_dir="models", names=None, verbose=True):
    """Downloads any missing model into `model_dir` and returns the directory as a Path."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in names or MODEL_URLS:
        path = model_dir / name
        if path.exists():
            continue
        if verbose:
            print(f"Downloading {name} ...")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URLS[name], tmp)
        tmp.replace(path)
    return model_dir
