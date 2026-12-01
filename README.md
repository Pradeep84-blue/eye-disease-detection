# 👁️ Eye Disease Detection using Deep Learning

A machine learning and deep learning web application for classifying retinal / eye fundus images into 4 categories:
1. **Cataract**
2. **Diabetic Retinopathy**
3. **Glaucoma**
4. **Normal**

---

## 🧠 Models & Dataset

| Model ID | Dataset | Classes | Architecture | Test Accuracy |
| :--- | :--- | :---: | :--- | :---: |
| `odir_4class_mobilenetv2` *(default)* | ODIR-5K 4-Class (`2,301` train / `576` test) | 4 | MobileNetV2 (Two-stage transfer learning) | **68.58%** |
| `conv2d_6-Eye_Disease-95.30` | Eye Disease 4-Class Dataset | 4 | Custom 6-Block Conv2D CNN | **95.30%** |

---

## 📂 Project Structure

```
eye-disease-detection/
├── backend/
│   ├── main.py                          # FastAPI backend server
│   ├── test_api.py                      # API & model inference tests
│   ├── requirements.txt                 # Python dependencies
│   ├── Dockerfile                       # Docker build file
│   └── model/
│       ├── odir_4class_mobilenetv2.keras
│       ├── odir_4class_mobilenetv2_metadata.json
│       └── conv2d_6-Eye_Disease-95.30.h5
├── frontend/                            # React + Vite frontend
│   ├── src/App.jsx
│   ├── src/index.css
│   └── package.json
├── training/
│   ├── dataset_downloader.py            # Dataset download & extraction script
│   ├── train.py                         # Model training script
│   └── Eye_Disease_Detection_Model_Development.ipynb
├── app_streamlit.py                     # Standalone Streamlit app
├── trial_images.zip                     # 4 sample images (one per class) for testing
├── run.ps1 / run.sh                     # Quick-start launchers
└── README.md
```

---

## 🚀 How to Run

### 1. FastAPI Backend + React Frontend
```powershell
# Terminal 1: Backend (http://localhost:8000)
cd backend
..\.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000

# Terminal 2: Frontend (http://localhost:3000)
cd frontend
npm install
npm run dev
```

### 2. Standalone Streamlit UI
```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app_streamlit.py
```

### 3. Training
```powershell
python training/dataset_downloader.py --source odir-4class --target-dir ./dataset_odir4 --max-per-class 800
python training/train.py --data-dir ./dataset_odir4 --arch mobilenetv2 --epochs 10 --finetune-epochs 5
```

### 4. Tests
```powershell
.\.venv\Scripts\python backend/test_api.py
```

---

## ⚠️ Disclaimer
This project is built for academic and educational purposes and is not a substitute for clinical medical diagnosis.
