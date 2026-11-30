"""
Project: AI-Based Sign-Language-to-Text and Voice Translator
Module: Landmark Dataset Collector for GRU Training (Stages 3 & 4)
File: Project Code/data/dataset_collector.py

Captures 30-frame temporal sequences of 63-D MediaPipe hand landmarks
and saves them as NumPy (.npy) files for future GRU deep learning training.
"""

import os
import sys
import time
import cv2
import numpy as np

# Ensure parent directory is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.camera import Camera
from src.hand_tracker import HandTracker
from src.utils import draw_hud_header, COLOR_PRIMARY_CYAN, COLOR_ACCENT_GREEN

# Configuration
DATA_DIR = os.path.join(os.path.dirname(__file__), "sample_gestures")
SEQUENCE_LENGTH = 30  # 30 frames per gesture sequence
ACTIONS = ["HELLO", "THANK_YOU", "YES", "NO", "WATER"]
NUM_SEQUENCES_PER_ACTION = 15


def record_dataset():
    """Interactive CLI to record landmark datasets for GRU training."""
    os.makedirs(DATA_DIR, exist_ok=True)
    for action in ACTIONS:
        os.makedirs(os.path.join(DATA_DIR, action), exist_ok=True)

    cam = Camera(camera_index=0, width=640, height=480)
    if not cam.start():
        print("[Error] Failed to open webcam.")
        return

    tracker = HandTracker(max_num_hands=1)

    print("\n" + "=" * 60)
    print("AI Sign Language Translator - Dataset Recorder")
    print(f"Actions to record: {ACTIONS}")
    print(f"Sequence length: {SEQUENCE_LENGTH} frames per sample")
    print("Press 'q' to quit at any time.")
    print("=" * 60 + "\n")

    try:
        for action in ACTIONS:
            action_dir = os.path.join(DATA_DIR, action)
            existing = len(os.listdir(action_dir))
            print(f"\n--> Preparing to record for gesture: '{action}'")
            print(f"    Current recorded samples: {existing}/{NUM_SEQUENCES_PER_ACTION}")
            print("    Get ready in front of the camera...")

            for seq in range(existing, NUM_SEQUENCES_PER_ACTION):
                # Countdown before capturing sequence
                for countdown in range(3, 0, -1):
                    t_end = time.time() + 1.0
                    while time.time() < t_end:
                        success, frame, _ = cam.read_frame()
                        if not success:
                            continue
                        tracker.find_hands(frame)
                        draw_hud_header(frame, title=f"RECORDING: {action}", subtitle=f"Sample {seq + 1}/{NUM_SEQUENCES_PER_ACTION}")
                        cv2.putText(
                            frame,
                            f"STARTING IN: {countdown}",
                            (180, 260),
                            cv2.FONT_HERSHEY_DUPLEX,
                            1.2,
                            COLOR_PRIMARY_CYAN,
                            2,
                            cv2.LINE_AA,
                        )
                        cv2.imshow("Dataset Recorder", frame)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            return

                # Record sequence of 30 frames
                sequence_landmarks = []
                frame_count = 0

                while frame_count < SEQUENCE_LENGTH:
                    success, frame, _ = cam.read_frame()
                    if not success:
                        continue

                    tracker.find_hands(frame)
                    hands = tracker.get_hands_data(frame)

                    if hands:
                        feat = hands[0]["feature_vector"]
                    else:
                        feat = np.zeros(63)

                    sequence_landmarks.append(feat)
                    frame_count += 1

                    draw_hud_header(frame, title=f"CAPTURING: {action}", subtitle=f"Frame {frame_count}/{SEQUENCE_LENGTH}")
                    cv2.putText(
                        frame,
                        f"RECORDING [{frame_count}/{SEQUENCE_LENGTH}]",
                        (170, 260),
                        cv2.FONT_HERSHEY_DUPLEX,
                        0.9,
                        COLOR_ACCENT_GREEN,
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.imshow("Dataset Recorder", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        return

                # Save sequence as .npy file
                save_path = os.path.join(action_dir, f"{seq}.npy")
                np.save(save_path, np.array(sequence_landmarks))
                print(f"  [Saved] Sequence {seq + 1} saved to: {save_path}")

    finally:
        cam.release()
        tracker.close()
        cv2.destroyAllWindows()
        print("\nRecorder closed cleanly.")


if __name__ == "__main__":
    record_dataset()
