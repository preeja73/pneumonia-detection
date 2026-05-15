"""FastAPI pneumonia API.

Training uses ImageDataGenerator / Keras image loading (same as load_img + img_to_array),
not PIL.resize + img_to_array — those can differ enough to flip predictions.

class_indices: {'NORMAL': 0, 'PNEUMONIA': 1}; sigmoid is P(PNEUMONIA).
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from tensorflow.keras.preprocessing.image import img_to_array, load_img

_BACKEND = Path(__file__).resolve().parent
_MODEL_PATH = _BACKEND / "model" / "pneumonia_model.h5"

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = tf.keras.models.load_model(_MODEL_PATH, compile=False)


@app.get("/")
def home():
    return {"message": "Pneumonia detection API is running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()

    # Keras load_img must see bytes it understands. Force 3-channel RGB so RGBA / P / CMYK
    # do not confuse downstream code (training images are RGB JPEGs).
    pil = Image.open(io.BytesIO(image_bytes))
    if pil.mode != "RGB":
        pil = pil.convert("RGB")
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    buf.seek(0)
    img = load_img(buf, target_size=(224, 224), color_mode="rgb")
    image_array = np.expand_dims(img_to_array(img) / 255.0, axis=0)

    raw = float(model.predict(image_array, verbose=0)[0][0])

    if raw > 0.5:
        result = "Pneumonia"
        confidence = raw * 100.0
        recommendation = (
            "Please consult a medical professional for proper diagnosis."
        )
    else:
        result = "Normal"
        confidence = (1.0 - raw) * 100.0
        recommendation = (
            "No pneumonia detected by the model. Consult a doctor if symptoms continue."
        )

    return {
        "prediction": result,
        "confidence": round(confidence, 2),
        "riskLevel": "High" if result == "Pneumonia" else "Low",
        "observation": (
            "The AI model detected patterns that may be associated with pneumonia."
            if result == "Pneumonia"
            else "The AI model did not detect pneumonia-related patterns in this image."
        ),
        "recommendation": recommendation,
        "disclaimer": (
            "This report is for educational purposes only and is not a replacement "
            "for professional medical diagnosis."
        ),
    }
