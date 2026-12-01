"""
Dataset Downloader for Eye Disease Detection
Supports:
1. 'odir-4class' (SM200203102097/eyeDiseasesDetectionModel - ODIR-5K filtered to 4 classes:
   Cataract, Diabetic Retinopathy, Glaucoma, Normal)
2. 'nks-4class' (nks9/NKS_EYE_DISEASE_CLASSIFICATION - 4,217 images across the 4 classes)
"""

import os
import io
import json
import argparse
import requests
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

ODIR_PARQUET_URL = (
    "https://huggingface.co/datasets/SM200203102097/eyeDiseasesDetectionModel/resolve/main/"
    "data/train-00000-of-00001-9324f98ada0e7dc1.parquet"
)
# ClassLabel order in SM200203102097/eyeDiseasesDetectionModel:
# 0: AMD, 1: Cataract, 2: Diabetes, 3: Glaucoma, 4: Hypertension, 5: Myopia, 6: Normal, 7: Other
ODIR_LABEL_MAP = {
    1: "Cataract",
    2: "Diabetic Retinopathy",
    3: "Glaucoma",
    6: "Normal",
}

NKS_URLS = {
    "train": [
        "https://huggingface.co/datasets/nks9/NKS_EYE_DISEASE_CLASSIFICATION/resolve/main/data/train-00000-of-00002.parquet",
        "https://huggingface.co/datasets/nks9/NKS_EYE_DISEASE_CLASSIFICATION/resolve/main/data/train-00001-of-00002.parquet",
    ],
    "test": [
        "https://huggingface.co/datasets/nks9/NKS_EYE_DISEASE_CLASSIFICATION/resolve/main/data/test-00000-of-00001.parquet",
    ],
}
NKS_LABEL_MAP = {
    0: "Cataract",
    1: "Diabetic Retinopathy",
    2: "Glaucoma",
    3: "Normal",
}


def _download_file(url: str, dest: str):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"Using cached parquet: {dest}", flush=True)
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"Downloading {url} ...", flush=True)
    with requests.get(url, stream=True, timeout=120, headers={"User-Agent": "Mozilla/5.0"}) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total and downloaded % (50 * 1024 * 1024) < 1024 * 1024:
                        print(f"  {downloaded / (1024**2):.1f} / {total / (1024**2):.1f} MB", flush=True)
    print(f"Saved parquet to {dest}", flush=True)


def _save_row_image(img_obj, dest_path: str):
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    if isinstance(img_obj, dict) and img_obj.get("bytes"):
        raw = img_obj["bytes"]
    elif isinstance(img_obj, bytes):
        raw = img_obj
    else:
        raise ValueError(f"Unsupported image column format: {type(img_obj)}")
    with Image.open(io.BytesIO(raw)) as im:
        im.convert("RGB").save(dest_path, format="JPEG", quality=92)


def download_odir_4class(target_dir: str = "./dataset_odir4", max_per_class: int = 800, test_size: float = 0.2):
    cache_parquet = os.path.join(target_dir, "_cache", "odir_train.parquet")
    _download_file(ODIR_PARQUET_URL, cache_parquet)

    print("Reading ODIR-5K parquet file...", flush=True)
    df = pd.read_parquet(cache_parquet)
    print(f"Total rows in ODIR-5K: {len(df)} | Raw label counts: {df['label'].value_counts().to_dict()}", flush=True)

    # Filter strictly to Cataract (1), Diabetes/DR (2), Glaucoma (3), Normal (6)
    df = df[df["label"].isin(ODIR_LABEL_MAP.keys())].copy()
    df["class_name"] = df["label"].map(ODIR_LABEL_MAP)

    # Cap per class to avoid extreme Normal imbalance while keeping strong diversity
    balanced_parts = []
    for cls_name, grp in df.groupby("class_name"):
        if max_per_class > 0 and len(grp) > max_per_class:
            grp = grp.sample(n=max_per_class, random_state=42)
        balanced_parts.append(grp)
    df_bal = pd.concat(balanced_parts, ignore_index=True)

    train_df, test_df = train_test_split(
        df_bal, test_size=test_size, stratify=df_bal["class_name"], random_state=42
    )

    print(f"Extracting {len(train_df)} train and {len(test_df)} test images into '{target_dir}'...", flush=True)
    for split_name, split_df in (("train", train_df), ("test", test_df)):
        for i, row in enumerate(split_df.itertuples(index=False)):
            cls_name = row.class_name
            dest = os.path.join(target_dir, split_name, cls_name, f"{split_name}_{i:05d}.jpg")
            if not os.path.exists(dest):
                _save_row_image(row.image, dest)

    print("\nODIR-5K 4-Class Dataset Ready:", flush=True)
    for split_name in ("train", "test"):
        print(f"  [{split_name}]", flush=True)
        split_dir = os.path.join(target_dir, split_name)
        for cls_name in sorted(os.listdir(split_dir)):
            p = os.path.join(split_dir, cls_name)
            if os.path.isdir(p):
                print(f"    - {cls_name}: {len(os.listdir(p))} images", flush=True)


def download_nks_4class(target_dir: str = "./dataset_nks4"):
    for split_name, urls in NKS_URLS.items():
        dfs = []
        for idx, u in enumerate(urls):
            p = os.path.join(target_dir, "_cache", f"{split_name}_{idx}.parquet")
            _download_file(u, p)
            dfs.append(pd.read_parquet(p))
        df = pd.concat(dfs, ignore_index=True)
        print(f"Extracting {len(df)} {split_name} images...", flush=True)
        for i, row in enumerate(df.itertuples(index=False)):
            cls_name = NKS_LABEL_MAP[int(row.label)]
            dest = os.path.join(target_dir, split_name, cls_name, f"{split_name}_{i:05d}.jpg")
            if not os.path.exists(dest):
                _save_row_image(row.image, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download 4-Class Eye Disease Dataset")
    parser.add_argument("--source", choices=["odir-4class", "nks-4class"], default="odir-4class")
    parser.add_argument("--target-dir", type=str, default="./dataset_odir4")
    parser.add_argument("--max-per-class", type=int, default=800, help="Max images per class for odir-4class (0 = all)")
    args = parser.parse_args()

    if args.source == "odir-4class":
        download_odir_4class(target_dir=args.target_dir, max_per_class=args.max_per_class)
    else:
        download_nks_4class(target_dir=args.target_dir)
