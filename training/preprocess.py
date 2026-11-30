"""
Project: AI-Based Sign-Language-to-Text and Voice Translator
Module: Landmark Feature Preprocessing & Caching (Stage 3 & 4)
File: training/preprocess.py

Handles missing landmarks, wrist-relative normalization, sequence padding/trimming,
Scikit-learn feature scaling, and .npy/.h5 dataset caching.
"""

import os
from typing import Dict, Any, List, Optional, Tuple
import h5py
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

DEFAULT_SEQUENCE_LENGTH = 30
DEFAULT_NUM_HANDS = 2
HAND_FEATURE_DIM = 63  # 21 landmarks * (x, y, z)
DEFAULT_NUM_FEATURES = DEFAULT_NUM_HANDS * HAND_FEATURE_DIM  # 126


def normalize_hand_landmarks(feature_vector: np.ndarray) -> np.ndarray:
    """
    Translates a 63-D hand landmark vector relative to the wrist (landmark 0)
    and scales by maximum palm/hand spread for translation & scale invariance.
    Returns zeros if the hand is missing (all zeros).
    """
    vec = np.asarray(feature_vector, dtype=np.float32).reshape(-1)
    if vec.size != HAND_FEATURE_DIM or np.allclose(vec, 0.0):
        return np.zeros(HAND_FEATURE_DIM, dtype=np.float32)

    pts = vec.reshape(21, 3).copy()
    wrist = pts[0].copy()
    pts = pts - wrist

    max_dist = float(np.max(np.linalg.norm(pts[:, :2], axis=1)))
    if max_dist > 1e-6:
        pts /= max_dist

    return pts.flatten().astype(np.float32)


def pack_hands_features(
    hands_data: List[Dict[str, Any]],
    num_hands: int = DEFAULT_NUM_HANDS,
    normalize: bool = True,
) -> np.ndarray:
    """
    Packs detected hands from HandTracker.get_hands_data() into a fixed-size
    feature vector (63-D for 1 hand, 126-D for 2 hands).

    CANONICAL HAND SLOT ALLOCATION:
    - Slot 1 [0:63]: Primary hand (always populated first regardless of MediaPipe left/right label).
    - Slot 2 [63:126]: Secondary hand (if 2 hands detected). If 2 hands are present,
      Slot 2 preserves relative 3D displacement between hands in indices [0:3]:
      (wrist2 - wrist1) / avg_scale, giving two-handed signs (Namaste, House, Friend, Boat)
      invariance to screen position while preserving spatial distance.
    - If only 1 hand is present, it is ALWAYS placed in Slot 1, and Slot 2 is zeros.
      This eliminates handedness confusion between mirrored webcam and unmirrored datasets.
    """
    if num_hands == 1:
        if not hands_data:
            return np.zeros(HAND_FEATURE_DIM, dtype=np.float32)
        vec = hands_data[0]["feature_vector"]
        return normalize_hand_landmarks(vec) if normalize else np.asarray(vec, dtype=np.float32)

    slot1_vec = np.zeros(HAND_FEATURE_DIM, dtype=np.float32)
    slot2_vec = np.zeros(HAND_FEATURE_DIM, dtype=np.float32)

    if not hands_data:
        return np.zeros(DEFAULT_NUM_FEATURES, dtype=np.float32)

    # Sort hands by screen horizontal position (left-to-right) for stable ordering when 2 hands exist
    sorted_hands = sorted(hands_data[:2], key=lambda h: float(np.mean(np.asarray(h["feature_vector"]).reshape(21, 3)[:, 0])))

    if len(sorted_hands) == 1:
        # Single hand: always assign to Slot 1
        vec = sorted_hands[0]["feature_vector"]
        slot1_vec = normalize_hand_landmarks(vec) if normalize else np.asarray(vec, dtype=np.float32)
    else:
        # Two hands present
        raw1 = np.asarray(sorted_hands[0]["feature_vector"], dtype=np.float32).reshape(21, 3)
        raw2 = np.asarray(sorted_hands[1]["feature_vector"], dtype=np.float32).reshape(21, 3)

        if normalize:
            wrist1 = raw1[0].copy()
            wrist2 = raw2[0].copy()

            p1 = raw1 - wrist1
            p2 = raw2 - wrist2

            s1 = float(np.max(np.linalg.norm(p1[:, :2], axis=1))) or 1.0
            s2 = float(np.max(np.linalg.norm(p2[:, :2], axis=1))) or 1.0
            avg_scale = max((s1 + s2) / 2.0, 1e-4)

            p1 /= max(s1, 1e-4)
            p2 /= max(s2, 1e-4)

            # Store relative 3D distance in slot2 wrist (indices 0:3)
            rel_wrist = (wrist2 - wrist1) / avg_scale
            p2[0] = rel_wrist

            slot1_vec = p1.flatten().astype(np.float32)
            slot2_vec = p2.flatten().astype(np.float32)
        else:
            slot1_vec = raw1.flatten().astype(np.float32)
            slot2_vec = raw2.flatten().astype(np.float32)

    return np.concatenate([slot1_vec, slot2_vec]).astype(np.float32)


def flip_packed_features(packed_features: np.ndarray) -> np.ndarray:
    """
    Horizontally mirrors a 126-D packed feature vector (negating x-coordinates and swapping slots).
    Used for mirror augmentation and runtime mirror invariance.
    """
    arr = np.asarray(packed_features, dtype=np.float32).copy()
    if arr.size != DEFAULT_NUM_FEATURES:
        return arr

    h1 = arr[:63].reshape(21, 3).copy()
    h2 = arr[63:].reshape(21, 3).copy()

    # Negate X coordinates
    h1[:, 0] = -h1[:, 0]
    h2[:, 0] = -h2[:, 0]

    # Swap hands if both exist
    if not np.allclose(h2, 0.0):
        # Swap slots and negate relative wrist X offset
        out = np.concatenate([h2.flatten(), h1.flatten()]).astype(np.float32)
    else:
        out = np.concatenate([h1.flatten(), h2.flatten()]).astype(np.float32)

    return out


def pad_or_trim_sequence(
    sequence: np.ndarray,
    target_length: int = DEFAULT_SEQUENCE_LENGTH,
) -> np.ndarray:
    """
    Pads shorter sequences by replicating the active frames (tiling pose) or
    uniformly samples/trims longer sequences to match target_length frames.
    Tiling partial frames preserves continuous gesture features rather than zeroing them.
    """
    seq = np.asarray(sequence, dtype=np.float32)
    if seq.ndim != 2:
        raise ValueError(f"Expected 2D sequence (frames, features), got shape {seq.shape}")

    num_frames, num_features = seq.shape
    if num_frames == target_length:
        return seq
    if num_frames > target_length:
        indices = np.linspace(0, num_frames - 1, target_length, dtype=int)
        return seq[indices]

    if num_frames == 0:
        return np.zeros((target_length, num_features), dtype=np.float32)

    # Replicate / tile sequence to fill target_length
    repeats = int(np.ceil(target_length / num_frames))
    tiled = np.tile(seq, (repeats, 1))
    return tiled[:target_length].astype(np.float32)


def preprocess_sequences(
    sequences: np.ndarray,
    scaler: Optional[StandardScaler] = None,
    fit_scaler: bool = False,
) -> Tuple[np.ndarray, StandardScaler]:
    """
    Replaces NaN/Inf values and applies Scikit-learn StandardScaler across
    all temporal frames of shape (num_samples, seq_len, num_features).
    """
    X = np.nan_to_num(np.asarray(sequences, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if X.ndim != 3:
        raise ValueError(f"Expected 3D tensor (samples, seq_len, features), got shape {X.shape}")

    n_samples, seq_len, n_features = X.shape
    flat = X.reshape(-1, n_features)

    if scaler is None:
        scaler = StandardScaler()
        fit_scaler = True

    if fit_scaler:
        scaled_flat = scaler.fit_transform(flat)
    else:
        scaled_flat = scaler.transform(flat)

    return scaled_flat.reshape(n_samples, seq_len, n_features).astype(np.float32), scaler


def save_scaler(scaler: StandardScaler, path: str) -> None:
    """Persists fitted StandardScaler to disk."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    joblib.dump(scaler, path)


def load_scaler(path: str) -> StandardScaler:
    """Loads a persisted StandardScaler from disk."""
    return joblib.load(path)


def save_dataset_h5(
    file_path: str,
    X: np.ndarray,
    y: np.ndarray,
    labels: Optional[List[str]] = None,
) -> None:
    """Caches preprocessed landmark sequences and labels into an HDF5 (.h5) file."""
    os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
    with h5py.File(file_path, "w") as hf:
        hf.create_dataset("X", data=np.asarray(X, dtype=np.float32), compression="gzip")
        hf.create_dataset("y", data=np.asarray(y, dtype=np.int64), compression="gzip")
        if labels is not None:
            hf.attrs["labels"] = [str(lbl) for lbl in labels]


def load_dataset_h5(file_path: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Loads cached landmark sequences, labels, and class names from an HDF5 (.h5) file."""
    with h5py.File(file_path, "r") as hf:
        X = np.asarray(hf["X"], dtype=np.float32)
        y = np.asarray(hf["y"], dtype=np.int64)
        raw_labels = hf.attrs.get("labels", [])
        labels = [
            lbl.decode("utf-8") if isinstance(lbl, bytes) else str(lbl)
            for lbl in raw_labels
        ]
    return X, y, labels
