"""
Project: AI-Based Sign-Language-to-Text and Voice Translator
Module: Standalone Desktop OpenCV Prototype
File: standalone_tracker.py

Runs real-time live camera hand and arm tracking, predicts 32 ISL signs
using the trained Bidirectional GRU model (with heuristic ASL fallback),
accumulates word sequences, synthesizes natural English via NLP, and
vocalizes speech via on-demand TTS.

Controls:
  's' : Vocalize current sentence or words aloud (Click-to-Speak)
  'u' : Undo last added word
  'c' : Clear accumulated word sequence and sentence buffer
  'm' : Toggle Recognition Engine (GRU 32 ISL <-> Rule-Based 10 ASL)
  'q' / ESC : Quit application
"""

import sys
import os
import argparse
import time
import cv2
import numpy as np

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.camera import Camera
from src.hand_tracker import HandTracker
from src.gesture_recognizer import GestureRecognizer
from src.gru_recognizer import GRURecognizer
from src.nlp_engine import NLPEngine, SentenceAccumulator
from src.tts_engine import TTSEngine
from src.utils import (
    draw_hud_header,
    COLOR_PRIMARY_CYAN,
    COLOR_ACCENT_GREEN,
    COLOR_ACCENT_ORANGE,
    COLOR_TEXT_WHITE,
    COLOR_DARK_BG,
)


def run_standalone(camera_index: int = 0):
    """Main loop for desktop OpenCV hand and arm tracker."""
    print("=" * 68)
    print("  AI Sign-Language-to-Text & Voice Translator (OpenCV Standalone)")
    print("=" * 68)
    print("  Initializing Camera & MediaPipe Tracking...")
    print("  Controls:")
    print("    [S] -> Speak current sentence or sign aloud")
    print("    [U] -> Undo last accumulated word")
    print("    [C] -> Clear word sequence and sentence buffer")
    print("    [M] -> Toggle Recognition Engine (GRU ML 32 ISL <-> Rule 10 ASL)")
    print("    [Q] -> Quit application (or press ESC)")
    print("=" * 68)

    # Initialize camera with automatic index fallback
    cam = Camera(camera_index=camera_index, width=640, height=480, mirror=True)
    camera_connected = cam.start()
    if not camera_connected:
        print(f"[Warning] Could not initialize webcam on index {camera_index}. Searching alternate cameras...")
        for alt_idx in [0, 1, 2]:
            if alt_idx == camera_index:
                continue
            cam = Camera(camera_index=alt_idx, width=640, height=480, mirror=True)
            if cam.start():
                print(f"[+] Successfully opened webcam index {alt_idx}.")
                camera_connected = True
                camera_index = alt_idx
                break

    if not camera_connected:
        print("=" * 68)
        print("[!] No physical webcam found on indices 0, 1, or 2.")
        print("    Running in Standby / Interactive Mode.")
        print("    Plug in your camera, or close any apps using it, then press 'r' to connect.")
        print("=" * 68)

    tracker = HandTracker(
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
        track_arms=True,
    )

    # Initialize both recognition engines
    rule_recognizer = GestureRecognizer(debounce_frames=6, cooldown_seconds=1.2)
    gru_recognizer = None
    try:
        gru_recognizer = GRURecognizer()
        num_classes = len(gru_recognizer.label_map)
        print(f"[+] Loaded GRU Neural Network successfully with {num_classes} ISL classes!")
    except Exception as exc:
        print(f"[Warning] Could not load GRURecognizer: {exc}. Defaulting to Rule-Based engine.")

    use_gru = gru_recognizer is not None
    nlp = NLPEngine()
    tts = TTSEngine(speech_rate=145)
    accumulator = SentenceAccumulator(nlp_engine=nlp, pause_threshold_seconds=1.8)

    window_name = "AI Sign Language Translator - 32 ISL Signs & Voice"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    # UI Interactive Buttons State
    current_sentence = ""
    speak_btn_rect = None
    clear_btn_rect = None
    undo_btn_rect = None
    model_btn_rect = None

    def on_mouse_click(event, x, y, flags, param):
        nonlocal current_sentence, speak_btn_rect, clear_btn_rect, undo_btn_rect, model_btn_rect, use_gru
        if event == cv2.EVENT_LBUTTONDOWN:
            # 1. Click-to-Speak button
            if speak_btn_rect:
                bx1, by1, bx2, by2 = speak_btn_rect
                if bx1 <= x <= bx2 and by1 <= y <= by2 and current_sentence:
                    print(f"[UI Click] Speak: \"{current_sentence}\"")
                    tts.speak_sentence(current_sentence)
                    return

            # 2. Undo button
            if undo_btn_rect:
                ux1, uy1, ux2, uy2 = undo_btn_rect
                if ux1 <= x <= ux2 and uy1 <= y <= uy2:
                    active_rec = gru_recognizer if (use_gru and gru_recognizer) else rule_recognizer
                    if active_rec.word_sequence:
                        popped = active_rec.word_sequence.pop()
                        if accumulator.current_words:
                            accumulator.current_words.pop()
                        print(f"[UI Click] Undid last word: \"{popped}\"")
                    return

            # 3. Clear button
            if clear_btn_rect:
                cx1, cy1, cx2, cy2 = clear_btn_rect
                if cx1 <= x <= cx2 and cy1 <= y <= cy2:
                    rule_recognizer.word_sequence.clear()
                    if gru_recognizer:
                        gru_recognizer.word_sequence.clear()
                    accumulator.clear()
                    print("[UI Click] Sequence and sentence buffer cleared.")
                    return

            # 4. Model switch button
            if model_btn_rect:
                mx1, my1, mx2, my2 = model_btn_rect
                if mx1 <= x <= mx2 and my1 <= y <= my2:
                    if gru_recognizer:
                        use_gru = not use_gru
                        engine_label = "GRU ML (32 ISL)" if use_gru else "Rule-Based (10 ASL)"
                        print(f"[UI Click] Switched Recognition Engine to: {engine_label}")
                    return

    cv2.setMouseCallback(window_name, on_mouse_click)

    try:
        while True:
            current_recognizer = gru_recognizer if (use_gru and gru_recognizer) else rule_recognizer
            engine_name = "GRU ML (32 ISL)" if (use_gru and gru_recognizer) else "Rule-Based (10 ASL)"

            if camera_connected:
                success, frame, fps = cam.read_frame()
                if not success or frame is None:
                    time.sleep(0.01)
                    continue
                # MediaPipe Hand & Arm Tracking
                frame = tracker.find_hands(frame, draw=True)
                hands_data = tracker.get_hands_data(frame)
                frame = tracker.draw_hand_overlays(frame, hands_data)
            else:
                # Standby Canvas when camera is disconnected or blocked
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                frame[:] = (22, 27, 36)
                fps = 30.0
                hands_data = []

                # Draw Standby Guide
                cv2.rectangle(frame, (50, 110), (590, 310), (32, 38, 50), -1)
                cv2.rectangle(frame, (50, 110), (590, 310), (0, 165, 255), 1)
                cv2.putText(frame, "WEBCAM IN STANDBY / DISCONNECTED", (90, 150), cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 165, 255), 1, cv2.LINE_AA)
                cv2.putText(frame, "1. Connect your webcam or enable Camera Privacy in Windows", (80, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1, cv2.LINE_AA)
                cv2.putText(frame, "2. Close any other app using camera (Zoom, Teams, etc.)", (80, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1, cv2.LINE_AA)
                cv2.putText(frame, "3. Press 'R' to detect and connect webcam instantly", (80, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 230, 118), 1, cv2.LINE_AA)
                cv2.putText(frame, "4. Press 'S' to test voice synthesis aloud", (80, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (56, 189, 248), 1, cv2.LINE_AA)

            # 2. Gesture Recognition & Word Sequencing
            gesture_info = current_recognizer.update(hands_data)
            active_gesture = gesture_info.get("active_gesture", "STANDBY")
            confidence = gesture_info.get("confidence", 0.0)
            sequence = getattr(current_recognizer, "word_sequence", gesture_info.get("sequence", []))

            # Gather newly stabilized words into accumulator
            if gesture_info.get("new_word_added") and sequence:
                accumulator.add_word(sequence[-1])

            # 3. NLP Sentence Synthesis
            sentence = nlp.gloss_to_sentence(sequence)
            accumulator.check_pause_and_finalize()

            h, w, _ = frame.shape

            # 4. Render HUD Header
            draw_hud_header(
                frame,
                title=f"AI SIGN TRANSLATOR [{engine_name}]",
                subtitle=f"FPS: {fps:.1f} | Hands: {len(hands_data)} | Latency: ~3ms | Press 's' to Speak",
            )

            # Switch Model Clickable Button (Top Left below header)
            model_btn_rect = (15, 66, 175, 92)
            cv2.rectangle(frame, (15, 66), (175, 92), (30, 41, 59), -1)
            cv2.rectangle(frame, (15, 66), (175, 92), (56, 189, 248), 1)
            cv2.putText(frame, "[M] Switch Model", (23, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (56, 189, 248), 1, cv2.LINE_AA)

            # Active Gesture Box (Top-Right)
            cv2.rectangle(frame, (w - 280, 10), (w - 10, 68), (20, 25, 35), -1)
            cv2.rectangle(frame, (w - 280, 10), (w - 10, 68), COLOR_PRIMARY_CYAN, 1)

            conf_str = f" ({int(confidence * 100)}%)" if confidence > 0 and active_gesture not in ("NO HAND DETECTED", "UNKNOWN", "COLLECTING FRAMES", "STANDBY") else ""
            sign_color = COLOR_ACCENT_GREEN if active_gesture not in ("NO HAND DETECTED", "UNKNOWN", "COLLECTING FRAMES", "STANDBY") else (180, 180, 180)
            cv2.putText(
                frame,
                f"Sign: {active_gesture}{conf_str}",
                (w - 270, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                sign_color,
                1,
                cv2.LINE_AA,
            )

            # Mini Confidence Bar
            bar_w = 250
            cv2.rectangle(frame, (w - 270, 46), (w - 270 + bar_w, 52), (40, 40, 50), -1)
            if confidence > 0 and active_gesture not in ("NO HAND DETECTED", "UNKNOWN", "STANDBY"):
                fill_w = int(bar_w * max(0.0, min(1.0, confidence)))
                cv2.rectangle(frame, (w - 270, 46), (w - 270 + fill_w, 52), (0, 230, 118), -1)

            # Buffer indicator for GRU
            if use_gru and hasattr(current_recognizer, "sequence_buffer"):
                buf_fill = len(current_recognizer.sequence_buffer)
                buf_cap = current_recognizer.input_seq_len
                cv2.putText(
                    frame,
                    f"Buffer: {buf_fill}/{buf_cap} frames (32 ISL)",
                    (w - 270, 64),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (56, 189, 248),
                    1,
                    cv2.LINE_AA,
                )

            # 5. Visual "SPEAKING..." Overlay Banner
            if tts.is_speaking:
                speak_text = tts.last_spoken or current_sentence
                spk_box_y = h - 180
                cv2.rectangle(frame, (15, spk_box_y), (w - 15, spk_box_y + 36), (15, 65, 35), -1)
                cv2.rectangle(frame, (15, spk_box_y), (w - 15, spk_box_y + 36), (0, 255, 127), 2)
                cv2.putText(
                    frame,
                    f"VOICE OUTPUT: \"{speak_text[:50]}\"",
                    (28, spk_box_y + 24),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.56,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            # 6. Interactive Click-to-Speak Button
            speak_candidate = (
                sentence
                or accumulator.get_current_sentence()
                or (" ".join(current_recognizer.word_sequence) if current_recognizer.word_sequence else "")
                or (active_gesture if active_gesture not in ("NO HAND DETECTED", "UNKNOWN", "STANDBY", "COLLECTING FRAMES") else "")
            )
            if speak_candidate:
                current_sentence = speak_candidate
                btn_h = 36
                btn_y1 = h - 138
                btn_y2 = btn_y1 + btn_h
                btn_x1 = 15
                btn_x2 = min(w - 15, btn_x1 + 490)
                speak_btn_rect = (btn_x1, btn_y1, btn_x2, btn_y2)

                # Vibrant interactive button
                cv2.rectangle(frame, (btn_x1, btn_y1), (btn_x2, btn_y2), (25, 95, 40), -1)
                cv2.rectangle(frame, (btn_x1, btn_y1), (btn_x2, btn_y2), (0, 230, 118), 2)
                btn_label = f"[CLICK TO SPEAK] \"{speak_candidate[:32]}\" (or press 's')"
                cv2.putText(
                    frame,
                    btn_label,
                    (btn_x1 + 10, btn_y1 + 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            else:
                speak_btn_rect = None

            # 7. Bottom Translation Banner (Words, Sentence & Controls)
            banner_overlay = frame.copy()
            cv2.rectangle(banner_overlay, (0, h - 96), (w, h), COLOR_DARK_BG, -1)
            cv2.addWeighted(banner_overlay, 0.88, frame, 0.12, 0, frame)

            # Words sequence display
            seq_text = " | ".join(sequence) if sequence else "[Sign to accumulate words...]"
            cv2.putText(
                frame,
                f"Words ({len(sequence)}): {seq_text}",
                (15, h - 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                COLOR_ACCENT_ORANGE,
                1,
                cv2.LINE_AA,
            )

            # Clickable [Undo] and [Clear] buttons on right of banner
            undo_btn_rect = (w - 170, h - 86, w - 95, h - 60)
            cv2.rectangle(frame, (w - 170, h - 86), (w - 95, h - 60), (35, 45, 65), -1)
            cv2.rectangle(frame, (w - 170, h - 86), (w - 95, h - 60), (56, 189, 248), 1)
            cv2.putText(frame, "[U] Undo", (w - 162, h - 68), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (56, 189, 248), 1, cv2.LINE_AA)

            clear_btn_rect = (w - 85, h - 86, w - 15, h - 60)
            cv2.rectangle(frame, (w - 85, h - 86), (w - 15, h - 60), (55, 30, 35), -1)
            cv2.rectangle(frame, (w - 85, h - 86), (w - 15, h - 60), (248, 113, 113), 1)
            cv2.putText(frame, "[C] Clear", (w - 80, h - 68), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (248, 113, 113), 1, cv2.LINE_AA)

            # Synthesized Sentence line
            sent_display = sentence if sentence else "Awaiting gestures to form sentence..."
            cv2.putText(
                frame,
                f"Sentence: \"{sent_display}\"",
                (15, h - 40),
                cv2.FONT_HERSHEY_DUPLEX,
                0.58,
                COLOR_TEXT_WHITE,
                1,
                cv2.LINE_AA,
            )

            # Footer Hotkeys Hint Bar
            cv2.putText(
                frame,
                "HOTKEYS:  [S] Speak  |  [U] Undo  |  [C] Clear  |  [M] Model  |  [R] Camera  |  [Q] Exit",
                (15, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (148, 163, 184),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, frame)

            # 8. Keyboard Controls
            wait_delay = 1 if camera_connected else 30
            key = cv2.waitKey(wait_delay) & 0xFF
            if key in (ord('q'), ord('Q'), 27):  # 'q' or ESC
                break
            elif key in (ord('r'), ord('R')):  # Reconnect camera
                print("[*] Probing cameras for connection...")
                for try_idx in [camera_index, 0, 1, 2]:
                    test_cam = Camera(camera_index=try_idx, width=640, height=480, mirror=True)
                    if test_cam.start():
                        cam.release()
                        cam = test_cam
                        camera_connected = True
                        camera_index = try_idx
                        print(f"[+] Webcam successfully connected on index {try_idx}!")
                        break
                if not camera_connected:
                    print("[!] No physical webcam found yet. Ensure webcam is plugged in and not in use by other apps.")
            elif key in (ord('m'), ord('M')):  # Toggle model
                if gru_recognizer:
                    use_gru = not use_gru
                    engine_label = "GRU ML (32 ISL)" if use_gru else "Rule-Based (10 ASL)"
                    print(f"[*] Switched Recognition Engine to: {engine_label}")
                else:
                    print("[!] GRU ML model not available to switch.")
            elif key in (ord('u'), ord('U')):  # Undo last word
                if current_recognizer.word_sequence:
                    popped = current_recognizer.word_sequence.pop()
                    if accumulator.current_words:
                        accumulator.current_words.pop()
                    print(f"[*] Undid last word: \"{popped}\"")
                else:
                    print("[*] Word sequence is already empty.")
            elif key in (ord('c'), ord('C')):  # Clear all
                rule_recognizer.word_sequence.clear()
                if gru_recognizer:
                    gru_recognizer.word_sequence.clear()
                accumulator.clear()
                print("[*] Sequence and sentence buffer cleared.")
            elif key in (ord('s'), ord('S')):  # Speak
                target_speech = (
                    current_sentence
                    or sentence
                    or accumulator.get_current_sentence()
                    or (" ".join(current_recognizer.word_sequence) if current_recognizer.word_sequence else "")
                    or (active_gesture if active_gesture not in ("NO HAND DETECTED", "UNKNOWN", "STANDBY", "COLLECTING FRAMES") else "")
                )
                if target_speech:
                    print(f"[*] Vocalizing speech: \"{target_speech}\"")
                    tts.speak_sentence(target_speech)
                else:
                    print("[*] No signs detected yet to vocalize.")

    finally:
        cam.release()
        tracker.close()
        tts.stop()
        cv2.destroyAllWindows()
        print("Application terminated cleanly.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Sign Language Translator Desktop Standalone App")
    parser.add_argument("--camera", "-c", type=int, default=0, help="Webcam device index (default: 0)")
    args = parser.parse_args()
    run_standalone(camera_index=args.camera)
