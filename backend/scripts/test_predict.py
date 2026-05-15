#!/usr/bin/env python3
"""Run the same preprocessing + model as the FastAPI /predict endpoint on a local file.

Usage (from repo root or from backend/):

  backend/venv/bin/python backend/scripts/test_predict.py /path/to/image.jpg
  cd backend && ./venv/bin/python scripts/test_predict.py ../some/xray.png
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.preprocessing.image import img_to_array, load_img

_BACKEND = Path(__file__).resolve().parents[1]
_MODEL_PATH = _BACKEND / "model" / "pneumonia_model.h5"


def preprocess(image_bytes: bytes) -> np.ndarray:
    """Keep in sync with backend/main.py predict()."""
    pil = Image.open(io.BytesIO(image_bytes))
    if pil.mode != "RGB":
        pil = pil.convert("RGB")
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    buf.seek(0)
    img = load_img(buf, target_size=(224, 224), color_mode="rgb")
    return np.expand_dims(img_to_array(img) / 255.0, axis=0)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python scripts/test_predict.py <path-to-image>", file=sys.stderr)
        sys.exit(1)

    path = Path(sys.argv[1]).expanduser().resolve()
    if not path.is_file():
        print("Not a file:", path, file=sys.stderr)
        sys.exit(1)

    if not _MODEL_PATH.is_file():
        print("Model missing:", _MODEL_PATH, file=sys.stderr)
        sys.exit(1)

    model = tf.keras.models.load_model(_MODEL_PATH, compile=False)
    batch = preprocess(path.read_bytes())
    raw = float(model.predict(batch, verbose=0)[0, 0])

    if raw > 0.5:
        label = "Pneumonia"
        confidence = raw * 100.0
    else:
        label = "Normal"
        confidence = (1.0 - raw) * 100.0

    print(f"File:       {path}")
    print(f"P(pneumonia) [sigmoid]: {raw:.6f}")
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.2f}% (for predicted class)")


if __name__ == "__main__":
    main()
