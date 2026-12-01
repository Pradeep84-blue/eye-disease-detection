"""
Eye Disease Detection - Model Training Pipeline
Supports:
- Any dataset structured as data_dir/{train,test}/<class>/ or data_dir/<class>/
- Architectures:
  1. mobilenetv2   (Fast & accurate Transfer Learning, ideal for CPU/Edge)
  2. efficientnetb0 / efficientnetb3 (ImageNet Transfer Learning)
  3. conv2d        (6-block Custom Conv2D CNN)
- Automatic class discovery, image sanitization, class-imbalance weighting,
  two-stage fine-tuning, test-set evaluation, and companion metadata JSON export.
"""

import os
import json
import time
import argparse
from datetime import datetime, timezone

import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers, callbacks
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

IMG_SIZE = (224, 224)
CHANNELS = 3


def sanitize_image_directory(root_dir: str) -> int:
    """Verify images can be decoded as RGB by PIL/TensorFlow; remove corrupt files if any."""
    removed = 0
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            fpath = os.path.join(dirpath, fname)
            ext = os.path.splitext(fname)[1].lower()
            if ext not in (".jpg", ".jpeg", ".png", ".bmp"):
                continue
            try:
                with Image.open(fpath) as im:
                    im.verify()
                # Re-open and ensure standard RGB JPEG/PNG readability
                with Image.open(fpath) as im:
                    if im.mode not in ("RGB", "L"):
                        im.convert("RGB").save(fpath)
            except Exception as e:
                print(f"  [Clean] Removing unreadable image {fpath}: {e}")
                os.remove(fpath)
                removed += 1
    return removed


def build_data_augmentation():
    """In-graph data augmentation applied only during training."""
    return models.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.08),
    ], name="data_augmentation")


def build_model(arch: str, num_classes: int, input_shape=(224, 224, 3)):
    """
    Constructs the requested model architecture.
    All models expect raw RGB images in range [0, 255] so inference preprocessing is uniform.
    """
    inputs = layers.Input(shape=input_shape)
    x = build_data_augmentation()(inputs)

    if arch == "conv2d":
        for filters in (64, 64, 128, 128, 128, 64):
            x = layers.Conv2D(filters, (3, 3), activation="relu", padding="valid")(x)
            x = layers.MaxPooling2D(pool_size=(2, 2))(x)
            x = layers.BatchNormalization()(x)
        x = layers.Flatten()(x)
        x = layers.Dense(256, activation="relu")(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dropout(0.2)(x)
        outputs = layers.Dense(num_classes, activation="softmax")(x)
        return models.Model(inputs, outputs, name="conv2d_eye_disease"), None

    if arch == "mobilenetv2":
        # MobileNetV2 expects [-1, 1]
        x_norm = layers.Rescaling(1.0 / 127.5, offset=-1.0)(x)
        base_model = tf.keras.applications.MobileNetV2(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
            pooling="avg",
        )
        base_model.trainable = False
        feat = base_model(x_norm, training=False)
        feat = layers.BatchNormalization()(feat)
        feat = layers.Dropout(0.35)(feat)
        feat = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(feat)
        feat = layers.Dropout(0.3)(feat)
        outputs = layers.Dense(num_classes, activation="softmax")(feat)
        return models.Model(inputs, outputs, name="mobilenetv2_eye_disease"), base_model

    if arch in ("efficientnetb0", "efficientnetb3"):
        eff_cls = (
            tf.keras.applications.EfficientNetB0
            if arch == "efficientnetb0"
            else tf.keras.applications.EfficientNetB3
        )
        # Keras EfficientNet expects [0, 255] directly
        base_model = eff_cls(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
            pooling="max",
        )
        base_model.trainable = False
        feat = base_model(x, training=False)
        feat = layers.BatchNormalization(axis=-1, momentum=0.99, epsilon=0.001)(feat)
        feat = layers.Dense(
            256,
            kernel_regularizer=regularizers.l2(0.016),
            activity_regularizer=regularizers.l1(0.006),
            bias_regularizer=regularizers.l1(0.006),
            activation="relu",
        )(feat)
        feat = layers.Dropout(0.45)(feat)
        outputs = layers.Dense(num_classes, activation="softmax")(feat)
        return models.Model(inputs, outputs, name=f"{arch}_eye_disease"), base_model

    raise ValueError(f"Unsupported architecture: {arch}")


def load_datasets(data_dir: str, batch_size: int = 32, val_split: float = 0.15, seed: int = 42):
    """
    Loads train, validation, and optional test tf.data.Datasets.
    Supports both:
      1) data_dir/train/<class> and data_dir/test/<class>
      2) data_dir/<class> (auto-split into train/val)
    """
    train_subdir = os.path.join(data_dir, "train")
    test_subdir = os.path.join(data_dir, "test")

    if os.path.isdir(train_subdir):
        print(f"Detected pre-split dataset in '{data_dir}' (train/ + test/).")
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_subdir,
            validation_split=val_split,
            subset="training",
            seed=seed,
            image_size=IMG_SIZE,
            batch_size=batch_size,
            label_mode="categorical",
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            train_subdir,
            validation_split=val_split,
            subset="validation",
            seed=seed,
            image_size=IMG_SIZE,
            batch_size=batch_size,
            label_mode="categorical",
        )
        class_names = train_ds.class_names
        if os.path.isdir(test_subdir):
            test_ds = tf.keras.utils.image_dataset_from_directory(
                test_subdir,
                image_size=IMG_SIZE,
                batch_size=batch_size,
                label_mode="categorical",
                class_names=class_names,
                shuffle=False,
            )
        else:
            test_ds = val_ds
    else:
        print(f"Detected single-directory dataset in '{data_dir}'. Splitting {1-val_split:.0%}/{val_split:.0%}.")
        train_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=val_split,
            subset="training",
            seed=seed,
            image_size=IMG_SIZE,
            batch_size=batch_size,
            label_mode="categorical",
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=val_split,
            subset="validation",
            seed=seed,
            image_size=IMG_SIZE,
            batch_size=batch_size,
            label_mode="categorical",
        )
        class_names = train_ds.class_names
        test_ds = val_ds

    # Compute balanced class weights from training labels
    y_train_indices = []
    for _, y_batch in train_ds:
        y_train_indices.extend(np.argmax(y_batch.numpy(), axis=1).tolist())
    y_train_indices = np.array(y_train_indices)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(class_names)),
        y=y_train_indices,
    )
    class_weights = {i: float(w) for i, w in enumerate(weights)}

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names, class_weights


def train(args):
    t0 = time.time()
    print("=== Starting Eye Disease Model Training ===")
    print(f"Dataset path      : {args.data_dir}")
    print(f"Dataset label     : {args.dataset_name}")
    print(f"Architecture      : {args.arch}")
    print(f"Epochs (head/ft)  : {args.epochs} / {args.finetune_epochs}")
    print(f"Batch Size        : {args.batch_size}")

    if not os.path.exists(args.data_dir):
        raise FileNotFoundError(f"Dataset directory not found: {args.data_dir}")

    print("Sanitizing dataset images...")
    removed = sanitize_image_directory(args.data_dir)
    if removed:
        print(f"Removed {removed} corrupt image(s).")

    train_ds, val_ds, test_ds, class_names, class_weights = load_datasets(
        args.data_dir, batch_size=args.batch_size, val_split=args.val_split
    )
    print(f"Discovered {len(class_names)} classes: {class_names}")
    print(f"Class weights: { {class_names[k]: round(v, 2) for k, v in class_weights.items()} }")

    model, base_model = build_model(args.arch, num_classes=len(class_names))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    model.summary()

    os.makedirs(os.path.dirname(os.path.abspath(args.output_model)), exist_ok=True)
    cb_list = [
        callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1),
        callbacks.ModelCheckpoint(args.output_model, monitor="val_accuracy", save_best_only=True, verbose=1),
    ]

    print("\n--- Stage 1: Training Classifier Head ---")
    hist1 = model.fit(
        train_ds,
        epochs=args.epochs,
        validation_data=val_ds,
        class_weight=class_weights,
        callbacks=cb_list,
    )
    best_stage1_val = max(hist1.history.get("val_accuracy", [0.0]))

    # Optional Stage 2: Fine-tune top backbone layers
    if base_model is not None and args.finetune_epochs > 0:
        print(f"\n--- Stage 2: Fine-tuning top backbone layers ({args.finetune_epochs} epochs, threshold={best_stage1_val:.4f}) ---")
        base_model.trainable = True
        # Freeze earlier layers, unfreeze last 40 layers (keep BatchNorm frozen for stability)
        freeze_until = max(0, len(base_model.layers) - 40)
        for layer in base_model.layers[:freeze_until]:
            layer.trainable = False
        for layer in base_model.layers[freeze_until:]:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr * 0.05),
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
            metrics=["accuracy"],
        )
        cb_ft = [
            callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
            callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-7, verbose=1),
            callbacks.ModelCheckpoint(
                args.output_model,
                monitor="val_accuracy",
                save_best_only=True,
                initial_value_threshold=best_stage1_val,
                verbose=1,
            ),
        ]
        model.fit(
            train_ds,
            epochs=args.finetune_epochs,
            validation_data=val_ds,
            class_weight=class_weights,
            callbacks=cb_ft,
        )

    # Load best checkpointed weights if saved
    if os.path.exists(args.output_model):
        model = tf.keras.models.load_model(args.output_model)

    print("\n=== Test Set Evaluation ===")
    test_loss, test_acc = model.evaluate(test_ds, verbose=1)
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc * 100:.2f}%")

    # Detailed per-class evaluation
    y_true = []
    for _, y_batch in test_ds:
        y_true.extend(np.argmax(y_batch.numpy(), axis=1).tolist())
    y_pred_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1).tolist()

    report_str = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()
    print("\nClassification Report:")
    print(report_str)

    # Save companion metadata JSON
    stem = os.path.splitext(args.output_model)[0]
    meta_path = f"{stem}_metadata.json"
    metadata = {
        "model_filename": os.path.basename(args.output_model),
        "dataset_name": args.dataset_name,
        "data_dir": os.path.abspath(args.data_dir),
        "architecture": args.arch,
        "img_size": list(IMG_SIZE),
        "class_names": class_names,
        "test_accuracy": round(float(test_acc), 4),
        "test_loss": round(float(test_loss), 4),
        "classification_report": report_dict,
        "confusion_matrix": cm,
        "training_seconds": round(time.time() - t0, 1),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved model metadata to: {meta_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Eye Disease Detection CNN")
    parser.add_argument("--data-dir", type=str, default="./dataset_odir4", help="Path to eye diseases dataset")
    parser.add_argument("--dataset-name", type=str, default="ODIR-5K 4-Class (Cataract, DR, Glaucoma, Normal)", help="Dataset description")
    parser.add_argument(
        "--arch",
        type=str,
        choices=["mobilenetv2", "efficientnetb0", "efficientnetb3", "conv2d"],
        default="mobilenetv2",
        help="Model backbone",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Stage 1 head training epochs")
    parser.add_argument("--finetune-epochs", type=int, default=5, help="Stage 2 fine-tuning epochs (0 to disable)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Initial learning rate")
    parser.add_argument("--val-split", type=float, default=0.15, help="Validation split fraction")
    parser.add_argument(
        "--output-model",
        type=str,
        default="backend/model/odir_4class_mobilenetv2.keras",
        help="Output model path (.keras or .h5)",
    )

    args = parser.parse_args()
    train(args)
