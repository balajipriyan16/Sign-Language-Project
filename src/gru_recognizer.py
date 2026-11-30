"""
Project: AI-Based Sign-Language-to-Text and Voice Translator
Module: GRU Temporal Sign Recognition Engine (Stages 4, 5 & 6)
File: src/gru_recognizer.py

Buffers frame landmark feature vectors into temporal sequences,
runs inference with the trained TensorFlow/Keras GRU model,
and builds debounced word/gloss sequences.
"""

from collections import deque
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
from tensorflow import keras

from training.preprocess import (
    DEFAULT_NUM_FEATURES,
    DEFAULT_SEQUENCE_LENGTH,
    HAND_FEATURE_DIM,
    pack_hands_features,
    pad_or_trim_sequence,
)


class GRURecognizer:
    """
    Temporal sequence sign classifier backed by a TensorFlow/Keras GRU model.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        label_map_path: Optional[str] = None,
        scaler_path: Optional[str] = None,
        confidence_threshold: float = 0.60,
        debounce_frames: int = 4,
        cooldown_seconds: float = 1.2,
    ):
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        models_dir = os.path.join(base_dir, "models")

        self.model_path = model_path or os.path.join(models_dir, "gru_sign_model.keras")
        self.label_map_path = label_map_path or os.path.join(models_dir, "label_map.json")
        self.scaler_path = scaler_path or os.path.join(models_dir, "feature_scaler.pkl")

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"GRU model not found at {self.model_path}. "
                "Run `python -m training.build_gru_model` or `python -m training.train_gru` first."
            )

        self.model = keras.models.load_model(self.model_path, compile=False)
        self.input_seq_len = int(self.model.input_shape[1] or DEFAULT_SEQUENCE_LENGTH)
        self.input_features = int(self.model.input_shape[2] or DEFAULT_NUM_FEATURES)
        self.num_hands = 1 if self.input_features == HAND_FEATURE_DIM else 2

        self.label_map: Dict[int, str] = {}
        if os.path.exists(self.label_map_path):
            with open(self.label_map_path, "r", encoding="utf-8") as f:
                raw_map = json.load(f)
            # Support both {"0": "Class"} and {"Class": 0} formats
            for k, v in raw_map.items():
                if isinstance(k, str) and k.isdigit():
                    self.label_map[int(k)] = str(v)
                elif isinstance(v, int):
                    self.label_map[int(v)] = str(k)
                else:
                    try:
                        self.label_map[int(k)] = str(v)
                    except ValueError:
                        try:
                            self.label_map[int(v)] = str(k)
                        except (ValueError, TypeError):
                            pass

        self.scaler = joblib.load(self.scaler_path) if os.path.exists(self.scaler_path) else None

        self.confidence_threshold = confidence_threshold
        self.debounce_frames = debounce_frames
        self.cooldown_seconds = cooldown_seconds

        # Compiled graph execution for ultra-low latency (<3ms instead of 56ms)
        try:
            import tensorflow as tf
            @tf.function(reduce_retracing=True)
            def _compiled_forward(x):
                return self.model(x, training=False)
            self._compiled_forward = _compiled_forward
            # Warm up graph execution
            dummy = tf.zeros((1, self.input_seq_len, self.input_features), dtype=tf.float32)
            _ = self._compiled_forward(dummy)
        except Exception:
            self._compiled_forward = None

        self.sequence_buffer: deque = deque(maxlen=self.input_seq_len)
        self.current_candidate: Optional[str] = None
        self.candidate_frame_count: int = 0
        self.active_gesture: str = "COLLECTING FRAMES"
        self.active_confidence: float = 0.0
        self._smoothed_probs: Optional[np.ndarray] = None
        self.smoothing_factor: float = 0.70

        self.word_sequence: List[str] = []
        self.last_added_word: Optional[str] = None
        self.last_added_time: float = 0.0

    def predict_sequence(self, sequence: np.ndarray) -> Tuple[str, float, np.ndarray]:
        """
        Runs an accelerated forward pass on a single temporal sequence of shape (seq_len, num_features).
        Returns (predicted_label, confidence, probability_vector).
        """
        seq = np.asarray(sequence, dtype=np.float32)
        expected = (self.input_seq_len, self.input_features)
        if seq.shape != expected:
            raise ValueError(f"Expected sequence shape {expected}, got {seq.shape}")

        if self.scaler is not None:
            seq = self.scaler.transform(seq).astype(np.float32)

        batch = np.expand_dims(seq, axis=0)

        # Fast path with compiled TensorFlow function
        if self._compiled_forward is not None:
            probs = self._compiled_forward(batch).numpy()[0]
        else:
            probs = self.model.predict(batch, verbose=0)[0]

        # Apply EMA probability smoothing to eliminate single-frame glitches
        if self._smoothed_probs is None or len(self._smoothed_probs) != len(probs):
            self._smoothed_probs = probs
        else:
            a = self.smoothing_factor
            self._smoothed_probs = a * self._smoothed_probs + (1.0 - a) * probs
        probs = self._smoothed_probs

        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx])
        label = self.label_map.get(pred_idx, f"CLASS_{pred_idx}")
        return label, confidence, probs

    def update(self, hands_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Appends current frame features to the sliding window and runs GRU inference.
        Uses pose tiling so predictions are available immediately from frame 1.
        """
        now = time.time()

        if not hands_data:
            self.sequence_buffer.clear()
            self._smoothed_probs = None
            self.current_candidate = None
            self.candidate_frame_count = 0
            self.active_gesture = "NO HAND DETECTED"
            self.active_confidence = 0.0
            return {
                "active_gesture": self.active_gesture,
                "confidence": self.active_confidence,
                "sequence": self.word_sequence,
                "new_word_added": False,
                "buffer_fill": 0,
                "buffer_capacity": self.input_seq_len,
            }

        frame_feat = pack_hands_features(hands_data, num_hands=self.num_hands, normalize=True)
        if frame_feat.shape[0] != self.input_features:
            padded = np.zeros(self.input_features, dtype=np.float32)
            copy_len = min(frame_feat.shape[0], self.input_features)
            padded[:copy_len] = frame_feat[:copy_len]
            frame_feat = padded

        self.sequence_buffer.append(frame_feat)

        # Tile current available frames so the user doesn't wait 30 frames before inference begins
        buf_list = list(self.sequence_buffer)
        buf_array = np.array(buf_list, dtype=np.float32)
        seq_array = pad_or_trim_sequence(buf_array, target_length=self.input_seq_len)

        raw_gesture, confidence, _ = self.predict_sequence(seq_array)

        new_word_added = False
        if confidence >= self.confidence_threshold:
            if raw_gesture == self.current_candidate:
                self.candidate_frame_count += 1
            else:
                self.current_candidate = raw_gesture
                self.candidate_frame_count = 1

            if self.candidate_frame_count >= self.debounce_frames:
                self.active_gesture = raw_gesture
                self.active_confidence = confidence

                if (
                    raw_gesture != self.last_added_word
                    or (now - self.last_added_time) > self.cooldown_seconds
                ):
                    self.word_sequence.append(raw_gesture)
                    self.last_added_word = raw_gesture
                    self.last_added_time = now
                    new_word_added = True
        else:
            self.candidate_frame_count = 0
            self.active_confidence = confidence

        return {
            "active_gesture": self.active_gesture,
            "confidence": self.active_confidence,
            "sequence": self.word_sequence,
            "new_word_added": new_word_added,
            "buffer_fill": len(self.sequence_buffer),
            "buffer_capacity": self.input_seq_len,
        }

    def clear(self) -> None:
        """Resets candidate and sequence state."""
        self.sequence_buffer.clear()
        self._smoothed_probs = None
        self.current_candidate = None
        self.candidate_frame_count = 0
        self.active_gesture = "STANDBY"
        self.active_confidence = 0.0
        self.word_sequence.clear()
        self.last_added_word = None

    def clear_sequence(self) -> None:
        """Clears the accumulated word sequence and sliding window."""
        self.word_sequence.clear()
        self.sequence_buffer.clear()
        self.last_added_word = None

    def pop_last_word(self) -> None:
        """Removes the most recent word from the sequence."""
        if self.word_sequence:
            self.word_sequence.pop()
            self.last_added_word = self.word_sequence[-1] if self.word_sequence else None
