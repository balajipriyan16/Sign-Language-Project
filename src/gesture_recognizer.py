"""
Project: AI-Based Sign-Language-to-Text and Voice Translator
Module: Gesture Recognition Engine & Word Sequence Generator
File: Project Code/src/gesture_recognizer.py

Analyzes hand landmarks, finger states, and geometric relations
to recognize sign language words and generate word sequences (Stage 5 & 6).
Includes debounce filtering to prevent rapid flickering.
"""

from typing import Dict, Any, List, Optional, Tuple
import time
import math
import numpy as np

from .utils import calculate_distance_2d


class GestureRecognizer:
    """
    Classifies hand landmark configurations into sign language glosses/words,
    maintains temporal stability, and builds multi-word phrases.
    """

    def __init__(self, debounce_frames: int = 3, cooldown_seconds: float = 1.0):
        self.debounce_frames = debounce_frames
        self.cooldown_seconds = cooldown_seconds

        # Frame history for stabilization
        self.current_candidate = None
        self.candidate_frame_count = 0

        # Confirmed active gesture
        self.active_gesture = "NO GESTURE"
        self.active_confidence = 0.0

        # Sequence state (accumulated words)
        self.word_sequence: List[str] = []
        self.last_added_word: Optional[str] = None
        self.last_added_time: float = 0.0

    def classify_hand(self, hand_data: Dict[str, Any]) -> Tuple[str, float]:
        """
        Rule-based and geometric classifier mapping 21 landmarks
        and finger states into sign words.
        Returns (predicted_word, confidence).
        """
        if not hand_data:
            return "NO GESTURE", 0.0

        fingers = hand_data["finger_status"]  # [thumb, index, middle, ring, pinky]
        norm = hand_data["landmarks_norm"]

        thumb, index, middle, ring, pinky = fingers

        # Distances between key points
        thumb_tip = norm[4]
        index_tip = norm[8]
        middle_tip = norm[12]
        ring_tip = norm[16]
        pinky_tip = norm[20]
        wrist = norm[0]

        dist_thumb_index = calculate_distance_2d(thumb_tip, index_tip)
        dist_thumb_middle = calculate_distance_2d(thumb_tip, middle_tip)
        dist_thumb_pinky = calculate_distance_2d(thumb_tip, pinky_tip)
        dist_index_middle = calculate_distance_2d(index_tip, middle_tip)

        # 1. "I LOVE YOU" (ASL): Thumb=1, Index=1, Middle=0, Ring=0, Pinky=1
        if thumb and index and not middle and not ring and pinky:
            return "I LOVE YOU", 0.94

        # 2. "WATER" (ASL 'W'): Index=1, Middle=1, Ring=1, Pinky=0
        if index and middle and ring and not pinky:
            return "WATER", 0.91

        # 3. "PEACE" / "VICTORY": Index=1, Middle=1, Ring=0, Pinky=0
        if index and middle and not ring and not pinky and dist_index_middle > 0.04:
            return "PEACE", 0.93

        # 4. "OK": Thumb and Index tips touch, Middle=1, Ring=1, Pinky=1
        if dist_thumb_index < 0.085 and middle and ring and pinky:
            return "OK", 0.92

        # 5. "YES": Closed fist / Thumbs Up (all 4 main fingers folded)
        if not index and not middle and not ring and not pinky:
            return "YES", 0.90

        # 6. "NO": Pinching / 2 fingers close together
        if index and middle and not ring and not pinky and dist_index_middle < 0.045:
            return "NO", 0.88
        if dist_thumb_index < 0.08 and dist_thumb_middle < 0.08 and not ring and not pinky:
            return "NO", 0.89

        # 7. "THANK YOU" / "HELLO": 4 main fingers extended (open hand)
        if index and middle and ring and pinky:
            if dist_index_middle < 0.06:
                return "THANK YOU", 0.89
            else:
                return "HELLO", 0.93

        # 8. "HELP": Thumb extended up/out, all 4 fingers curled
        if thumb and not index and not middle and not ring and not pinky:
            return "HELP", 0.88

        # 9. Single Pointing ("YOU" / "I")
        if index and not middle and not ring and not pinky:
            return "YOU", 0.86

        return "UNKNOWN", 0.40

    def update(self, hands_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Processes detected hands, updates temporal debounce filter,
        and appends new words to the sequence when stabilized.
        """
        now = time.time()

        if not hands_data:
            self.current_candidate = None
            self.candidate_frame_count = 0
            self.active_gesture = "NO HAND DETECTED"
            self.active_confidence = 0.0
            return {
                "active_gesture": self.active_gesture,
                "confidence": self.active_confidence,
                "sequence": self.word_sequence,
                "new_word_added": False,
            }

        # Analyze primary hand (first detected hand)
        primary_hand = hands_data[0]
        raw_gesture, confidence = self.classify_hand(primary_hand)

        # Check debounce smoothing
        new_word_added = False
        if raw_gesture == self.current_candidate and raw_gesture not in ("UNKNOWN", "NO GESTURE"):
            self.candidate_frame_count += 1
            if self.candidate_frame_count >= self.debounce_frames:
                self.active_gesture = raw_gesture
                self.active_confidence = confidence

                # Check if this should be appended as a new word in the sequence
                # (prevent duplicate rapid spam with cooldown period)
                can_add = (
                    (raw_gesture != self.last_added_word) or
                    (now - self.last_added_time > self.cooldown_seconds)
                )

                if can_add and raw_gesture in [
                    "HELLO", "THANK YOU", "YES", "NO", "I LOVE YOU",
                    "WATER", "PEACE", "OK", "HELP", "YOU"
                ]:
                    self.word_sequence.append(raw_gesture)
                    self.last_added_word = raw_gesture
                    self.last_added_time = now
                    new_word_added = True
        else:
            self.current_candidate = raw_gesture
            self.candidate_frame_count = 1

        return {
            "active_gesture": self.active_gesture,
            "confidence": self.active_confidence,
            "sequence": self.word_sequence,
            "new_word_added": new_word_added,
        }

    def clear_sequence(self):
        """Clears the accumulated word sequence."""
        self.word_sequence.clear()
        self.last_added_word = None

    def pop_last_word(self):
        """Removes the most recent word from the sequence."""
        if self.word_sequence:
            self.word_sequence.pop()
            self.last_added_word = self.word_sequence[-1] if self.word_sequence else None
