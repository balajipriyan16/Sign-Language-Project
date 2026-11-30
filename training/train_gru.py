"""
Project: AI-Based Sign-Language-to-Text and Voice Translator
Module: GRU Training Pipeline (Stages 3, 4 & 5)
File: training/train_gru.py

Loads recorded .npy landmark sequences (from data/raw/ or data/sample_gestures/),
preprocesses & scales them, caches to data/processed/dataset.h5, trains the
TensorFlow/Keras GRU classifier, evaluates on a validation split, and saves
artifacts into models/.
"""

import argparse
import json
import os
from typing import List, Tuple
import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from tensorflow import keras

from .build_gru_model import build_gru_model
from .preprocess import (
    DEFAULT_SEQUENCE_LENGTH,
    pad_or_trim_sequence,
    preprocess_sequences,
    save_dataset_h5,
    save_scaler,
)


def load_manifest_dataset(
    manifest_csv: str,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
) -> Tuple[np.ndarray, np.ndarray]:
    """Loads sequences and labels from an .npz bundle or manifest CSV."""
    npz_candidate = manifest_csv.replace("_manifest.csv", "_data.npz")
    if os.path.isfile(npz_candidate):
        data = np.load(npz_candidate)
        sequences = data["sequences"]
        labels = data["labels"]
        if sequences.shape[1] != sequence_length:
            sequences = np.array([pad_or_trim_sequence(s, target_length=sequence_length) for s in sequences], dtype=np.float32)
        return np.asarray(sequences, dtype=np.float32), np.asarray(labels, dtype=np.int64)

    import pandas as pd
    if not os.path.isfile(manifest_csv):
        raise FileNotFoundError(f"Manifest not found: {manifest_csv}")
    df = pd.read_csv(manifest_csv)
    sequences = [pad_or_trim_sequence(np.load(p), target_length=sequence_length) for p in df["filepath"] if os.path.exists(p)]
    labels = [int(lbl) for p, lbl in zip(df["filepath"], df["label_index"]) if os.path.exists(p)]
    return np.asarray(sequences, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def load_raw_npy_dataset(
    data_dir: str,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Loads <data_dir>/<CLASS_NAME>/*.npy sequences into uniform arrays X and y.
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    class_names = sorted(
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    )
    if not class_names:
        raise ValueError(f"No class subdirectories found in {data_dir}")

    sequences = []
    labels = []
    active_classes = []

    for class_name in class_names:
        class_dir = os.path.join(data_dir, class_name)
        npy_files = sorted(f for f in os.listdir(class_dir) if f.endswith(".npy"))
        if not npy_files:
            continue

        class_idx = len(active_classes)
        active_classes.append(class_name.replace("_", " "))

        for fname in npy_files:
            arr = np.load(os.path.join(class_dir, fname))
            seq = pad_or_trim_sequence(arr, target_length=sequence_length)
            sequences.append(seq)
            labels.append(class_idx)

    if not sequences:
        raise ValueError(f"No .npy sequence files found inside {data_dir}")

    return np.asarray(sequences, dtype=np.float32), np.asarray(labels, dtype=np.int64), active_classes


def train_pipeline(
    data_dir: str,
    models_dir: str,
    processed_dir: str,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    epochs: int = 40,
    batch_size: int = 16,
) -> dict:
    """Runs end-to-end preprocessing, GRU training, evaluation, and model export."""
    train_manifest = os.path.join(processed_dir, "train_manifest.csv")
    val_manifest = os.path.join(processed_dir, "valid_manifest.csv")
    test_manifest = os.path.join(processed_dir, "test_manifest.csv")
    full_label_map_file = os.path.join(models_dir, "label_map_full.json")

    # If manifests exist, use the verified 32-class splits
    if os.path.isfile(train_manifest) and os.path.isfile(val_manifest) and os.path.isfile(full_label_map_file):
        print(f"[+] Loading dataset from manifests in {processed_dir}...")
        with open(full_label_map_file, "r", encoding="utf-8") as map_f:
            full_map = json.load(map_f)
        class_names = [name for name, _ in sorted(full_map.items(), key=lambda x: x[1])]

        X_train_raw, y_train = load_manifest_dataset(train_manifest, sequence_length=sequence_length)
        X_val_raw, y_val = load_manifest_dataset(val_manifest, sequence_length=sequence_length)
        print(f"[+] Loaded {len(X_train_raw)} train samples and {len(X_val_raw)} val samples across {len(class_names)} classes.")
    else:
        print(f"[+] Loading dataset from directory tree: {data_dir}...")
        X_raw, y, class_names = load_raw_npy_dataset(data_dir, sequence_length=sequence_length)
        X_train_raw, X_val_raw, y_train, y_val = train_test_split(
            X_raw,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y if len(np.unique(y)) > 1 and len(y) >= 2 * len(np.unique(y)) else None,
        )

    num_features = X_train_raw.shape[2]

    X_train, scaler = preprocess_sequences(X_train_raw, fit_scaler=True)
    X_val, _ = preprocess_sequences(X_val_raw, scaler=scaler, fit_scaler=False)

    os.makedirs(processed_dir, exist_ok=True)
    save_dataset_h5(os.path.join(processed_dir, "train_dataset.h5"), X_train, y_train, class_names)
    save_dataset_h5(os.path.join(processed_dir, "val_dataset.h5"), X_val, y_val, class_names)

    model = build_gru_model(
        sequence_length=sequence_length,
        num_features=num_features,
        num_classes=len(class_names),
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    y_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
    report = classification_report(y_val, y_pred, target_names=class_names, zero_division=0)

    test_metrics = {}
    if os.path.isfile(test_manifest):
        X_test_raw, y_test = load_manifest_dataset(test_manifest, sequence_length=sequence_length)
        X_test, _ = preprocess_sequences(X_test_raw, scaler=scaler, fit_scaler=False)
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
        y_test_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
        test_report = classification_report(y_test, y_test_pred, target_names=class_names, zero_division=0)
        print(f"[+] Test Evaluation: Loss: {test_loss:.4f}, Accuracy: {test_acc:.4f}")
        test_metrics = {"test_loss": float(test_loss), "test_accuracy": float(test_acc)}

    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "gru_sign_model.keras")
    scaler_path = os.path.join(models_dir, "feature_scaler.pkl")
    label_map_path = os.path.join(models_dir, "label_map.json")
    metadata_path = os.path.join(models_dir, "model_metadata.json")

    model.save(model_path)
    save_scaler(scaler, scaler_path)

    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump({str(i): lbl for i, lbl in enumerate(class_names)}, f, indent=2)

    metadata_payload = {
        "model_name": "SignLanguageGRU",
        "sequence_length": sequence_length,
        "num_features": num_features,
        "num_classes": len(class_names),
        "trained_on_real_data": True,
        "val_loss": float(val_loss),
        "val_accuracy": float(val_acc),
        "epochs_ran": len(history.history.get("loss", [])),
    }
    metadata_payload.update(test_metrics)

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata_payload, f, indent=2)

    print(f"[+] Training complete. Val accuracy: {val_acc:.4f}")
    print(report)
    # Save training artifacts for analytics
    import pathlib
    analytics_dir = pathlib.Path(__file__).resolve().parents[1] / "analytics"
    analytics_dir.mkdir(parents=True, exist_ok=True)
    # Save history JSON
    history_path = analytics_dir / "training_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history.history, f, indent=2)
    # Save validation predictions and true labels
    val_pred_path = analytics_dir / "val_predictions.npy"
    val_true_path = analytics_dir / "val_true.npy"
    np.save(val_pred_path, y_pred)
    np.save(val_true_path, y_val)
    # Save class names
    classes_path = analytics_dir / "class_names.json"
    with open(classes_path, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    # Save classification report
    report_path = analytics_dir / "classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    return {
        "model_path": model_path,
        "scaler_path": scaler_path,
        "label_map_path": label_map_path,
        "metadata_path": metadata_path,
        "history_path": str(history_path),
        "val_pred_path": str(val_pred_path),
        "val_true_path": str(val_true_path),
        "val_loss": float(val_loss),
        "val_accuracy": float(val_acc),
    }


def main():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    default_raw = os.path.join(base_dir, "data", "raw")
    default_sample = os.path.join(base_dir, "data", "sample_gestures")
    default_data = default_raw if os.path.isdir(default_raw) and os.listdir(default_raw) else default_sample

    parser = argparse.ArgumentParser(description="Train GRU Sign Language Recognition Model")
    parser.add_argument("--data-dir", default=default_data, help="Path to class-subdirectoried .npy dataset")
    parser.add_argument("--models-dir", default=os.path.join(base_dir, "models"))
    parser.add_argument("--processed-dir", default=os.path.join(base_dir, "data", "processed"))
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQUENCE_LENGTH)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    train_pipeline(
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        processed_dir=args.processed_dir,
        sequence_length=args.seq_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
