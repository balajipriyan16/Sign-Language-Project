"""
Project: AI-Based Sign-Language-to-Text and Voice Translator
Module: GRU Deep Learning Architecture Builder (Stage 5)
File: training/build_gru_model.py

Defines the TensorFlow/Keras GRU sequence model for sign/gesture recognition
and provides a helper to initialize & save a baseline model when none exists yet.
"""

import json
import os
from typing import List, Optional, Tuple
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .preprocess import DEFAULT_NUM_FEATURES, DEFAULT_SEQUENCE_LENGTH


def load_vocabulary_labels(vocab_path: str) -> List[str]:
    """Loads gloss labels from data/vocabulary.json."""
    if os.path.exists(vocab_path):
        with open(vocab_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        glosses = [item["gloss"] for item in data.get("gestures", []) if "gloss" in item]
        if glosses:
            return glosses
    return [
        "HELLO",
        "THANK YOU",
        "YES",
        "NO",
        "I LOVE YOU",
        "WATER",
        "PEACE",
        "OK",
        "HELP",
        "YOU",
    ]


def build_gru_model(
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    num_features: int = DEFAULT_NUM_FEATURES,
    num_classes: int = 10,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """
    Builds and compiles a multi-layer GRU neural network for temporal sign classification.
    Input shape: (batch_size, sequence_length, num_features)
    Output shape: (batch_size, num_classes) softmax probabilities
    """
    inputs = keras.Input(shape=(sequence_length, num_features), name="landmark_sequence")
    x = layers.Masking(mask_value=0.0, name="zero_frame_mask")(inputs)
    x = layers.GRU(64, return_sequences=True, name="gru_1")(x)
    x = layers.Dropout(0.2, name="dropout_1")(x)
    x = layers.GRU(128, return_sequences=True, name="gru_2")(x)
    x = layers.Dropout(0.2, name="dropout_2")(x)
    x = layers.GRU(64, return_sequences=False, name="gru_3")(x)
    x = layers.Dense(64, activation="relu", name="dense_features")(x)
    x = layers.Dropout(0.2, name="dropout_3")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="sign_probabilities")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="SignLanguageGRU")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def create_and_save_baseline_model(
    base_dir: Optional[str] = None,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    num_features: int = DEFAULT_NUM_FEATURES,
) -> Tuple[str, str, str]:
    """
    Creates an initialized baseline GRU model, label_map.json, and model_metadata.json
    in the models/ directory so the inference pipeline can be verified prior to dataset training.
    """
    if base_dir is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    vocab_path = os.path.join(base_dir, "data", "vocabulary.json")
    labels = load_vocabulary_labels(vocab_path)

    model = build_gru_model(
        sequence_length=sequence_length,
        num_features=num_features,
        num_classes=len(labels),
    )

    # Warm up model graph with one dummy forward pass
    dummy_input = np.zeros((1, sequence_length, num_features), dtype=np.float32)
    _ = model.predict(dummy_input, verbose=0)

    model_path = os.path.join(models_dir, "gru_sign_model.keras")
    label_map_path = os.path.join(models_dir, "label_map.json")
    metadata_path = os.path.join(models_dir, "model_metadata.json")

    model.save(model_path)

    label_map = {str(idx): label for idx, label in enumerate(labels)}
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)

    metadata = {
        "model_name": "SignLanguageGRU",
        "architecture": "GRU(64)->GRU(128)->GRU(64)->Dense(64)->Softmax",
        "sequence_length": sequence_length,
        "num_features": num_features,
        "num_classes": len(labels),
        "trained_on_real_data": False,
        "status": "initialized_baseline_ready_for_training",
        "tensorflow_version": tf.__version__,
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return model_path, label_map_path, metadata_path


if __name__ == "__main__":
    m_path, l_path, meta_path = create_and_save_baseline_model()
    print(f"[+] Baseline GRU model saved to: {m_path}")
    print(f"[+] Label map saved to:          {l_path}")
    print(f"[+] Metadata saved to:           {meta_path}")
