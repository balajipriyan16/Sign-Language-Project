"""
Comprehensive Module & Model Verification Suite
File: tests/test_all_modules.py

Checks every module in the Sign Language Translator pipeline before dataset ingestion:
  1. data/vocabulary.json & entry scripts syntax/imports
  2. src/utils.py (math & HUD drawing)
  3. src/camera.py (Camera class & optional webcam probe)
  4. src/hand_tracker.py (MediaPipe landmark extraction & finger states)
  5. src/gesture_recognizer.py (rule-based classifier + debounce/sequence)
  6. training/preprocess.py (normalization, padding, StandardScaler, .h5 caching)
  7. training/build_gru_model.py & training/train_gru.py (GRU creation & synthetic train smoke test)
  8. src/gru_recognizer.py (saved GRU model loading, response & latency check)
  9. src/nlp_engine.py (gloss-to-sentence + transformers T5 readiness)
 10. src/tts_engine.py (non-blocking pyttsx3 speech queue)
"""

import json
import os
import py_compile
import sys
import tempfile
import time
import unittest
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


class TestAllModulesAndModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from training.build_gru_model import create_and_save_baseline_model

        cls.model_path = os.path.join(BASE_DIR, "models", "gru_sign_model.keras")
        cls.label_map_path = os.path.join(BASE_DIR, "models", "label_map.json")
        if not os.path.exists(cls.model_path) or not os.path.exists(cls.label_map_path):
            create_and_save_baseline_model(base_dir=BASE_DIR)

    def test_01_vocabulary_and_entry_scripts(self):
        vocab_path = os.path.join(BASE_DIR, "data", "vocabulary.json")
        self.assertTrue(os.path.exists(vocab_path))
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        self.assertGreaterEqual(len(vocab.get("gestures", [])), 10)

        for script in ["app.py", "standalone_tracker.py", os.path.join("data", "dataset_collector.py")]:
            full_path = os.path.join(BASE_DIR, script)
            self.assertTrue(os.path.exists(full_path), f"Missing {script}")
            py_compile.compile(full_path, doraise=True)

    def test_02_utils(self):
        from src.utils import (
            calculate_angle_3pts,
            calculate_distance_2d,
            calculate_distance_3d,
            draw_hud_header,
            draw_status_badge,
            draw_styled_box,
        )

        self.assertAlmostEqual(calculate_distance_2d((0, 0), (3, 4)), 5.0, places=5)
        self.assertAlmostEqual(calculate_distance_3d((0, 0, 0), (1, 2, 2)), 3.0, places=5)
        self.assertAlmostEqual(calculate_angle_3pts((1, 0), (0, 0), (0, 1)), 90.0, places=4)

        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        draw_styled_box(canvas, (50, 50), (200, 200))
        draw_hud_header(canvas, title="TEST", subtitle="HUD")
        draw_status_badge(canvas, "OK")
        self.assertGreater(int(canvas.sum()), 0)

    def test_03_camera_module(self):
        from src.camera import Camera

        cam = Camera(camera_index=0, width=640, height=480, mirror=True)
        ok, frame, fps = cam.read_frame()
        self.assertFalse(ok)
        self.assertIsNone(frame)
        self.assertEqual(fps, 0.0)

        started = cam.start()
        if started:
            ok, frame, fps = cam.read_frame()
            cam.release()
            self.assertTrue(ok)
            self.assertEqual(frame.shape[1], 640)
        else:
            cam.release()
            print("[INFO] Camera hardware not opened in this environment; safe fallback verified.")

    def test_04_hand_tracker(self):
        from src.hand_tracker import HandTracker

        tracker = HandTracker(max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        try:
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            out = tracker.find_hands(blank, draw=True)
            self.assertEqual(out.shape, (480, 640, 3))
            hands = tracker.get_hands_data(blank)
            self.assertIsInstance(hands, list)

            # Synthetic open-hand landmarks (all tips extended far from wrist)
            open_hand = [(0.5, 0.8, 0.0)] * 21
            open_hand[2] = (0.45, 0.72, 0.0)
            open_hand[4] = (0.30, 0.65, 0.0)  # thumb tip far from MCP9
            open_hand[9] = (0.50, 0.60, 0.0)
            for pip_idx, tip_idx, x_pos in [(6, 8, 0.42), (10, 12, 0.50), (14, 16, 0.58), (18, 20, 0.66)]:
                open_hand[pip_idx] = (x_pos, 0.55, 0.0)
                open_hand[tip_idx] = (x_pos, 0.30, 0.0)

            fingers = tracker._evaluate_fingers(open_hand, "Right")
            self.assertEqual(fingers, [True, True, True, True, True])
        finally:
            tracker.close()

    def test_05_rule_gesture_recognizer(self):
        from src.gesture_recognizer import GestureRecognizer

        rec = GestureRecognizer(debounce_frames=2, cooldown_seconds=0.05)

        def make_hand(fingers, dist_im=0.1, dist_ti=0.2, dist_tm=0.2):
            lm = [(0.5, 0.5, 0.0)] * 21
            lm[4] = (0.5 + dist_ti, 0.5, 0.0)
            lm[8] = (0.5, 0.5, 0.0)
            lm[12] = (0.5 + dist_im, 0.5, 0.0)
            return [{"finger_status": fingers, "landmarks_norm": lm}]

        hello_hand = make_hand([True, True, True, True, True], dist_im=0.12)
        res1 = rec.update(hello_hand)
        self.assertFalse(res1["new_word_added"])
        res2 = rec.update(hello_hand)
        self.assertTrue(res2["new_word_added"])
        self.assertEqual(res2["active_gesture"], "HELLO")
        self.assertEqual(rec.word_sequence, ["HELLO"])

        rec.pop_last_word()
        self.assertEqual(rec.word_sequence, [])
        rec.clear_sequence()

    def test_06_preprocessing_and_h5_cache(self):
        from training.preprocess import (
            load_dataset_h5,
            normalize_hand_landmarks,
            pack_hands_features,
            pad_or_trim_sequence,
            preprocess_sequences,
            save_dataset_h5,
        )

        raw_vec = np.random.default_rng(7).normal(0.5, 0.05, size=(63,)).astype(np.float32)
        norm_vec = normalize_hand_landmarks(raw_vec)
        self.assertEqual(norm_vec.shape, (63,))
        self.assertTrue(np.allclose(norm_vec[:3], 0.0, atol=1e-5))  # wrist at origin

        packed = pack_hands_features([{"label": "Right", "feature_vector": raw_vec}], num_hands=2)
        self.assertEqual(packed.shape, (126,))

        short_seq = np.ones((12, 126), dtype=np.float32)
        padded = pad_or_trim_sequence(short_seq, target_length=30)
        self.assertEqual(padded.shape, (30, 126))
        # Replicated / tiled padding preserves pose continuity
        self.assertTrue(np.allclose(padded[12:], short_seq[-1]))

        long_seq = np.ones((45, 126), dtype=np.float32)
        trimmed = pad_or_trim_sequence(long_seq, target_length=30)
        self.assertEqual(trimmed.shape, (30, 126))

        X = np.random.default_rng(1).normal(size=(8, 30, 126)).astype(np.float32)
        y = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
        X_scaled, scaler = preprocess_sequences(X, fit_scaler=True)
        self.assertEqual(X_scaled.shape, (8, 30, 126))
        self.assertIsNotNone(scaler)

        with tempfile.TemporaryDirectory() as tmpdir:
            h5_path = os.path.join(tmpdir, "cache.h5")
            save_dataset_h5(h5_path, X_scaled, y, labels=["HELLO", "WATER"])
            X_loaded, y_loaded, labels_loaded = load_dataset_h5(h5_path)
            self.assertEqual(X_loaded.shape, X_scaled.shape)
            self.assertEqual(y_loaded.tolist(), y.tolist())
            self.assertEqual(labels_loaded, ["HELLO", "WATER"])

    def test_07_gru_model_response_and_inference(self):
        from src.gru_recognizer import GRURecognizer

        self.assertTrue(os.path.exists(self.model_path), "GRU model file was not created")
        self.assertTrue(os.path.exists(self.label_map_path), "label_map.json was not created")

        gru = GRURecognizer(
            model_path=self.model_path,
            label_map_path=self.label_map_path,
            confidence_threshold=0.05,
            debounce_frames=1,
            cooldown_seconds=0.0,
        )
        self.assertEqual(gru.input_seq_len, 30)
        self.assertEqual(gru.input_features, 126)

        rng = np.random.default_rng(42)
        test_seq = rng.normal(0.0, 0.5, size=(30, 126)).astype(np.float32)
        t0 = time.perf_counter()
        label, conf, probs = gru.predict_sequence(test_seq)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertIn(label, gru.label_map.values())
        self.assertEqual(len(probs), len(gru.label_map))
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=4)
        self.assertGreaterEqual(conf, 0.0)
        self.assertLessEqual(conf, 1.0)
        print(f"[INFO] GRU inference responded: label={label}, conf={conf:.4f}, latency={elapsed_ms:.1f} ms")

        # Streaming window test (30 frames)
        sample_hand = [{"label": "Right", "feature_vector": rng.normal(0.5, 0.1, size=(63,)).astype(np.float32)}]
        out = None
        for _ in range(30):
            out = gru.update(sample_hand)
        self.assertIsNotNone(out)
        self.assertEqual(out["buffer_fill"], 30)
        self.assertIn(out["active_gesture"], list(gru.label_map.values()) + ["UNCERTAIN"])

    def test_08_synthetic_training_pipeline(self):
        from training.train_gru import train_pipeline

        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_dir = os.path.join(tmpdir, "raw")
            models_dir = os.path.join(tmpdir, "models")
            proc_dir = os.path.join(tmpdir, "processed")

            for cls_idx, cls_name in enumerate(["HELLO", "WATER"]):
                cls_dir = os.path.join(raw_dir, cls_name)
                os.makedirs(cls_dir, exist_ok=True)
                for sample_idx in range(5):
                    seq = rng.normal(loc=float(cls_idx), scale=0.2, size=(30, 126)).astype(np.float32)
                    np.save(os.path.join(cls_dir, f"{sample_idx}.npy"), seq)

            result = train_pipeline(
                data_dir=raw_dir,
                models_dir=models_dir,
                processed_dir=proc_dir,
                sequence_length=30,
                epochs=2,
                batch_size=4,
            )
            self.assertTrue(os.path.exists(result["model_path"]))
            self.assertTrue(os.path.exists(result["scaler_path"]))
            self.assertTrue(os.path.exists(result["label_map_path"]))
            self.assertTrue(os.path.exists(os.path.join(proc_dir, "train_dataset.h5")))

    def test_09_nlp_and_transformers_readiness(self):
        import nltk
        import transformers
        import sentencepiece
        from src.nlp_engine import NLPEngine

        self.assertTrue(hasattr(nltk, "pos_tag"))
        self.assertTrue(hasattr(transformers, "AutoTokenizer"))
        self.assertTrue(hasattr(sentencepiece, "SentencePieceProcessor"))

        nlp = NLPEngine(use_t5=False)
        self.assertEqual(nlp.gloss_to_sentence(["HELLO", "THANK YOU"]), "Hello, thank you!")
        self.assertEqual(nlp.gloss_to_sentence(["I", "WANT", "WATER"]), "I, Want, Water.")
        self.assertEqual(nlp.gloss_to_sentence([]), "")

    def test_10_tts_engine(self):
        from src.tts_engine import TTSEngine

        tts = TTSEngine(speech_rate=160, volume=0.0)
        try:
            self.assertTrue(tts.worker_thread.is_alive())
            tts.speak("")
            tts.speak("System check complete")
            time.sleep(0.3)
        finally:
            tts.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
