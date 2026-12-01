"""
Eye Disease Detection - FastAPI Backend Server
Classifies retinal/ocular images into 4 classes:
- Cataract
- Diabetic Retinopathy
- Glaucoma
- Normal
"""

import os
import json
from io import BytesIO
from typing import Dict, Any, Optional

import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import tensorflow as tf

app = FastAPI(
    title="Eye Disease Detection API",
    description="Deep Learning API for Eye Disease Classification (Cataract, Diabetic Retinopathy, Glaucoma, Normal)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DISEASE_INFO: Dict[str, Dict[str, Any]] = {
    "Normal": {
        "description": "Healthy retinal structure with no visible signs of cataract opacity, diabetic lesions, or optic nerve cupping.",
        "recommendations": [
            "Maintain regular annual eye check-ups.",
            "Protect eyes from UV exposure with sunglasses.",
        ],
    },
    "Cataract": {
        "description": "Clouding of the natural crystalline lens inside the eye, leading to blurred vision, glare, and reduced contrast.",
        "recommendations": [
            "Consult an ophthalmologist for a slit-lamp eye examination.",
            "Discuss corrective lenses or cataract surgery if daily vision is affected.",
        ],
    },
    "Diabetic Retinopathy": {
        "description": "Damage to retinal blood vessels caused by diabetes, presenting with microaneurysms, hemorrhages, or exudates.",
        "recommendations": [
            "Schedule a dilated retinal exam and OCT scan with a retina specialist.",
            "Maintain strict blood sugar (HbA1c) and blood pressure control.",
        ],
    },
    "Glaucoma": {
        "description": "Optic nerve damage often linked to elevated intraocular pressure, causing progressive peripheral vision loss.",
        "recommendations": [
            "Get intraocular pressure (tonometry) and visual field testing promptly.",
            "Follow prescribed eye drops or specialist treatment to protect vision.",
        ],
    },
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {}
DEFAULT_MODEL_ID: Optional[str] = None


def load_model_registry():
    """Discover and load all .keras / .h5 models in backend/model/."""
    global DEFAULT_MODEL_ID
    MODEL_REGISTRY.clear()

    if not os.path.isdir(MODEL_DIR):
        print(f"Warning: Model directory not found: {MODEL_DIR}")
        return

    files = sorted(os.listdir(MODEL_DIR))
    model_files = [f for f in files if f.endswith((".keras", ".h5"))]
    model_files.sort(key=lambda x: (0 if "odir_4class" in x else 1, 0 if x.endswith(".keras") else 1, x))

    for fname in model_files:
        fpath = os.path.join(MODEL_DIR, fname)
        stem = os.path.splitext(fname)[0]
        meta_path = os.path.join(MODEL_DIR, f"{stem}_metadata.json")

        meta: Dict[str, Any] = {}
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as mf:
                    meta = json.load(mf)
            except Exception as e:
                print(f"Warning: Could not read metadata {meta_path}: {e}")

        if not meta:
            meta = {
                "dataset_name": "Eye Disease Classification Dataset (4-Class)",
                "architecture": "conv2d-6",
                "img_size": [224, 224],
                "class_names": ["Cataract", "Diabetic Retinopathy", "Glaucoma", "Normal"],
                "test_accuracy": 0.9530,
            }

        try:
            print(f"Loading model '{stem}' from: {fpath}")
            loaded_model = tf.keras.models.load_model(fpath)
            MODEL_REGISTRY[stem] = {
                "id": stem,
                "filename": fname,
                "path": fpath,
                "model": loaded_model,
                "dataset_name": meta.get("dataset_name", "Eye Disease Dataset"),
                "architecture": meta.get("architecture", "CNN"),
                "img_size": tuple(meta.get("img_size", [224, 224])),
                "class_names": meta.get("class_names", []),
                "test_accuracy": meta.get("test_accuracy"),
                "classification_report": meta.get("classification_report"),
                "trained_at": meta.get("trained_at"),
            }
            if DEFAULT_MODEL_ID is None:
                DEFAULT_MODEL_ID = stem
            print(f"  [OK] Loaded '{stem}' ({len(MODEL_REGISTRY[stem]['class_names'])} classes)")
        except Exception as e:
            print(f"  [Error] Failed to load model '{fname}': {e}")


load_model_registry()


def read_file_as_image(data: bytes) -> np.ndarray:
    """Reads raw image bytes into an RGB numpy array."""
    try:
        pil_image = Image.open(BytesIO(data))
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")
        return np.array(pil_image)
    except Exception as e:
        raise ValueError(f"Invalid image format: {e}")


def preprocess_image(image_array: np.ndarray, target_size=(224, 224)) -> np.ndarray:
    """Resizes RGB image to model input dimensions and adds batch dimension."""
    resized = cv2.resize(image_array, target_size)
    return np.expand_dims(resized, axis=0)


@app.get("/")
async def root():
    """Health check and API overview."""
    active = MODEL_REGISTRY.get(DEFAULT_MODEL_ID) if DEFAULT_MODEL_ID else None
    return {
        "status": "online",
        "service": "Eye Disease Detection API",
        "model_loaded": active is not None,
        "default_model": DEFAULT_MODEL_ID,
        "available_models": list(MODEL_REGISTRY.keys()),
        "classes": active["class_names"] if active else [],
        "endpoints": {
            "ping": "GET /ping",
            "models": "GET /models",
            "classes": "GET /classes",
            "predict": "POST /predict?model_id=...",
        },
    }


@app.get("/ping")
async def ping():
    """Liveness probe."""
    return "Hello, I am alive"


@app.get("/models")
async def list_models():
    """List all loaded models and their dataset/accuracy metadata."""
    return {
        "default_model": DEFAULT_MODEL_ID,
        "models": [
            {
                "id": m["id"],
                "filename": m["filename"],
                "dataset_name": m["dataset_name"],
                "architecture": m["architecture"],
                "img_size": list(m["img_size"]),
                "classes": m["class_names"],
                "num_classes": len(m["class_names"]),
                "test_accuracy": m["test_accuracy"],
                "trained_at": m["trained_at"],
                "is_default": m["id"] == DEFAULT_MODEL_ID,
            }
            for m in MODEL_REGISTRY.values()
        ],
    }


@app.get("/classes")
async def get_classes(model_id: Optional[str] = Query(default=None)):
    """Returns supported disease classes and metadata."""
    target_id = model_id or DEFAULT_MODEL_ID
    if not target_id or target_id not in MODEL_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Model '{target_id}' not found.")

    entry = MODEL_REGISTRY[target_id]
    return {
        "model_id": target_id,
        "dataset_name": entry["dataset_name"],
        "classes": entry["class_names"],
        "details": {c: DISEASE_INFO.get(c, {}) for c in entry["class_names"]},
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_id: Optional[str] = Query(default=None, description="Optional model ID from GET /models"),
):
    """Classify uploaded eye / retinal image into one of 4 categories."""
    target_id = model_id or DEFAULT_MODEL_ID
    if not target_id or target_id not in MODEL_REGISTRY:
        raise HTTPException(
            status_code=503,
            detail=f"Requested model '{target_id}' is not loaded. Available: {list(MODEL_REGISTRY.keys())}",
        )

    entry = MODEL_REGISTRY[target_id]
    model = entry["model"]
    class_names = entry["class_names"]
    img_size = entry["img_size"]

    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded file type '{file.content_type}' is not supported. Please upload an image.",
        )

    try:
        raw_bytes = await file.read()
        image = read_file_as_image(raw_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process image: {str(e)}")

    processed_batch = preprocess_image(image, target_size=img_size)

    try:
        predictions = model.predict(processed_batch, verbose=0)
        prob_array = predictions[0]

        pred_index = int(np.argmax(prob_array))
        predicted_class = class_names[pred_index]
        confidence = float(prob_array[pred_index])

        probabilities = {
            class_names[i]: round(float(prob_array[i]), 4)
            for i in range(len(class_names))
        }
        sorted_probs = dict(sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True))

        info = DISEASE_INFO.get(predicted_class, {})

        return {
            "model_id": target_id,
            "dataset_name": entry["dataset_name"],
            "class": predicted_class,
            "confidence": confidence,
            "probabilities": sorted_probs,
            "clinical_info": info,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
