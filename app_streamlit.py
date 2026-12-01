"""
Eye Disease Detection - Standalone Streamlit Application
Classifies retinal images into: Cataract, Diabetic Retinopathy, Glaucoma, and Normal.
Run:
    streamlit run app_streamlit.py
"""

import os
import json
import cv2
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf

st.set_page_config(
    page_title="Eye Disease Detection",
    page_icon="👁️",
    layout="centered",
)

DISEASE_INFO = {
    "Normal": ("🟢 Normal", "#16a34a", "Healthy retina with no visible signs of eye disease."),
    "Cataract": ("🟡 Cataract", "#d97706", "Clouding of the eye lens causing blurred or dim vision."),
    "Diabetic Retinopathy": ("🔴 Diabetic Retinopathy", "#dc2626", "Retinal blood vessel damage related to diabetes."),
    "Glaucoma": ("🟣 Glaucoma", "#7c3aed", "Optic nerve damage often associated with high eye pressure."),
}


@st.cache_resource
def discover_and_load_models():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, "backend", "model")
    registry = {}
    if not os.path.isdir(model_dir):
        return registry

    files = sorted(
        [f for f in os.listdir(model_dir) if f.endswith((".keras", ".h5"))],
        key=lambda x: (0 if "odir_4class" in x else 1, 0 if x.endswith(".keras") else 1, x),
    )
    for fname in files:
        stem = os.path.splitext(fname)[0]
        fpath = os.path.join(model_dir, fname)
        meta_path = os.path.join(model_dir, f"{stem}_metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as mf:
                meta = json.load(mf)
        else:
            meta = {
                "dataset_name": "Eye Disease Dataset (4-Class)",
                "architecture": "conv2d-6",
                "img_size": [224, 224],
                "class_names": ["Cataract", "Diabetic Retinopathy", "Glaucoma", "Normal"],
                "test_accuracy": 0.9530,
            }
        registry[stem] = {
            "model": tf.keras.models.load_model(fpath),
            "meta": meta,
            "filename": fname,
        }
    return registry


registry = discover_and_load_models()

st.title("👁️ Eye Disease Detection")
st.write("Upload a retinal / eye image to classify **Cataract**, **Diabetic Retinopathy**, **Glaucoma**, or **Normal**.")

if not registry:
    st.error("No trained models found in `backend/model/`.")
    st.stop()

selected_id = st.selectbox(
    "Select Model",
    options=list(registry.keys()),
    format_func=lambda k: f"{k} ({registry[k]['meta'].get('architecture')})",
)
active = registry[selected_id]
meta = active["meta"]
class_names = meta["class_names"]

uploaded_file = st.file_uploader("Choose an eye image", type=["jpg", "jpeg", "png", "bmp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=360)

    if st.button("Predict Disease", type="primary"):
        with st.spinner("Analyzing..."):
            img_arr = np.array(image)
            img_size = tuple(meta.get("img_size", [224, 224]))
            resized = cv2.resize(img_arr, img_size)
            batch = np.expand_dims(resized, axis=0)

            preds = active["model"].predict(batch, verbose=0)[0]
            pred_idx = int(np.argmax(preds))
            predicted_class = class_names[pred_idx]
            confidence = float(preds[pred_idx])

            badge, color, desc = DISEASE_INFO.get(predicted_class, (predicted_class, "#2563eb", ""))
            st.success(f"**Prediction:** {badge} — **Confidence:** {confidence * 100:.2f}%")
            if desc:
                st.write(desc)

            st.subheader("Class Probabilities")
            for c_name, p_val in sorted(zip(class_names, preds), key=lambda x: float(x[1]), reverse=True):
                prob = float(p_val)
                st.write(f"{c_name}: `{prob * 100:.2f}%`")
                st.progress(prob)
