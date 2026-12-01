"""
Test suite for Eye Disease Detection FastAPI backend (4-Class Classification)
"""

import os
import io
import zipfile
from PIL import Image
from fastapi.testclient import TestClient
from main import app, MODEL_REGISTRY, DEFAULT_MODEL_ID

client = TestClient(app)
EXPECTED_4_CLASSES = {"Cataract", "Diabetic Retinopathy", "Glaucoma", "Normal"}


def create_dummy_image(color=(128, 64, 32), size=(224, 224)):
    file_bytes = io.BytesIO()
    image = Image.new("RGB", size, color=color)
    image.save(file_bytes, format="JPEG")
    file_bytes.seek(0)
    return file_bytes


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert data["model_loaded"] is True
    assert data["default_model"] == DEFAULT_MODEL_ID
    assert set(data["classes"]) == EXPECTED_4_CLASSES


def test_ping_endpoint():
    response = client.get("/ping")
    assert response.status_code == 200
    assert response.json() == "Hello, I am alive"


def test_models_endpoint():
    response = client.get("/models")
    assert response.status_code == 200
    data = response.json()
    assert len(data["models"]) >= 1
    for m in data["models"]:
        assert set(m["classes"]) == EXPECTED_4_CLASSES
        assert m["num_classes"] == 4


def test_classes_endpoint():
    response = client.get("/classes")
    assert response.status_code == 200
    data = response.json()
    assert data["model_id"] == DEFAULT_MODEL_ID
    assert set(data["classes"]) == EXPECTED_4_CLASSES


def test_predict_all_loaded_models():
    for model_id in MODEL_REGISTRY:
        dummy_img = create_dummy_image()
        response = client.post(
            f"/predict?model_id={model_id}",
            files={"file": ("test.jpg", dummy_img, "image/jpeg")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["model_id"] == model_id
        assert data["class"] in EXPECTED_4_CLASSES
        assert 0.0 <= data["confidence"] <= 1.0
        assert set(data["probabilities"].keys()) == EXPECTED_4_CLASSES


def test_predict_trial_zip_images():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    zip_path = os.path.join(base_dir, "trial_images.zip")
    if not os.path.exists(zip_path):
        return

    expected_map = {
        "cataract.jpg": "Cataract",
        "diabetic_retinopathy.jpg": "Diabetic Retinopathy",
        "glaucoma.jpg": "Glaucoma",
        "normal.jpg": "Normal",
    }
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            fname = os.path.basename(member)
            if fname in expected_map:
                raw = zf.read(member)
                resp = client.post(
                    "/predict",
                    files={"file": (fname, io.BytesIO(raw), "image/jpeg")},
                )
                assert resp.status_code == 200
                data = resp.json()
                print(f"[Zip Trial] {fname:<26} -> {data['class']:<22} ({data['confidence']*100:.2f}%)")
                assert data["class"] == expected_map[fname]


if __name__ == "__main__":
    test_root_endpoint()
    test_ping_endpoint()
    test_models_endpoint()
    test_classes_endpoint()
    test_predict_all_loaded_models()
    test_predict_trial_zip_images()
    print("All 4-class backend API tests passed successfully!")
