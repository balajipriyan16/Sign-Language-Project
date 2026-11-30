"""
Project: AI-Based Sign-Language-to-Text and Voice Translator
Module: Streamlit Web Application Frontend Prototype
File: Project Code/app.py

Interactive dashboard featuring real-time webcam streaming, MediaPipe hand
tracking lines, gesture classification, multi-word phrase accumulation,
NLP grammar translation, and text-to-speech voice output.
"""

import os
import sys
import time
import json
import cv2
import numpy as np
import streamlit as st

# Ensure project code directory is accessible for imports
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from src.camera import Camera
from src.hand_tracker import HandTracker
from src.gesture_recognizer import GestureRecognizer
from src.gru_recognizer import GRURecognizer
from src.nlp_engine import NLPEngine, SentenceAccumulator
from src.tts_engine import TTSEngine

# Page Configuration
st.set_page_config(
    page_title="AI Sign Language Translator",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling (Dark Modern Tech Aesthetics)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main {
        background-color: #0b0f19;
    }

    .app-title {
        background: linear-gradient(135deg, #00d2ff 0%, #3a7bd5 50%, #00e676 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 2px;
    }

    .app-subtitle {
        color: #94a3b8;
        font-size: 0.95rem;
        margin-bottom: 18px;
    }

    .status-card {
        background: linear-gradient(145deg, #131c2e, #18243c);
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    }

    .card-label {
        color: #64748b;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
        margin-bottom: 6px;
    }

    .card-value {
        color: #00e676;
        font-size: 1.6rem;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
    }

    .word-badge {
        display: inline-block;
        background: rgba(0, 210, 255, 0.15);
        color: #00d2ff;
        border: 1px solid rgba(0, 210, 255, 0.4);
        border-radius: 8px;
        padding: 6px 14px;
        font-size: 1.05rem;
        font-weight: 600;
        margin-right: 8px;
        margin-bottom: 8px;
    }

    .pipeline-chip {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        background-color: #1e293b;
        color: #38bdf8;
        margin-right: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_tts_engine():
    """Initializes and caches the background TTS engine."""
    return TTSEngine(speech_rate=145)


@st.cache_resource
def load_nlp_engine():
    """Initializes and caches the NLP engine."""
    return NLPEngine()


@st.cache_resource
def load_gru_recognizer():
    """Initializes and caches the trained 32-class GRU neural network recognizer."""
    model_path = os.path.join(BASE_DIR, "models", "gru_sign_model.keras")
    label_map_path = os.path.join(BASE_DIR, "models", "label_map.json")
    scaler_path = os.path.join(BASE_DIR, "models", "feature_scaler.pkl")
    return GRURecognizer(
        model_path=model_path,
        label_map_path=label_map_path,
        scaler_path=scaler_path,
    )


@st.cache_data
def load_vocabulary():
    """Loads gesture definitions from vocabulary.json."""
    vocab_path = os.path.join(BASE_DIR, "data", "vocabulary.json")
    if os.path.exists(vocab_path):
        with open(vocab_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"gestures": []}


# Initialize Session State
if "accumulated_words" not in st.session_state:
    st.session_state.accumulated_words = []
if "last_sentence" not in st.session_state:
    st.session_state.last_sentence = ""
if "gesture_history" not in st.session_state:
    st.session_state.gesture_history = []
if "camera_running" not in st.session_state:
    st.session_state.camera_running = False

tts_engine = load_tts_engine()
nlp_engine = load_nlp_engine()
vocab_data = load_vocabulary()

# ==================== SIDEBAR CONTROLS ====================
with st.sidebar:
    st.markdown("### ⚙️ Video & Tracking Controls")

    # Camera toggle
    cam_toggle = st.toggle("🔴 Enable Webcam Stream", value=st.session_state.camera_running)
    if cam_toggle != st.session_state.camera_running:
        st.session_state.camera_running = cam_toggle
        st.rerun()

    camera_idx = st.number_input("Webcam Device Index", min_value=0, max_value=3, value=0, step=1)
    mirror_camera = st.checkbox("Mirror Camera View", value=True)
    draw_skeletal_lines = st.checkbox("Show Handtracking Lines", value=True)
    track_arms = st.checkbox("Track Arms & Shoulders", value=True, help="Enable full upper-body tracking connecting shoulders through elbows to hands")
    draw_box_overlays = st.checkbox("Show Bounding Box & HUD", value=True)

    st.markdown("---")
    st.markdown("### 🎯 Detection Confidence")
    min_detect_conf = st.slider("Detection Confidence", 0.3, 1.0, 0.65, 0.05)
    min_track_conf = st.slider("Tracking Confidence", 0.3, 1.0, 0.65, 0.05)
    debounce_frames = st.slider("Debounce Stabilization Frames", 3, 15, 6, 1)

    st.markdown("---")
    st.markdown("### 🔊 Text-to-Speech (TTS) & Voice Output")
    st.info("🗣️ **On-Demand Speech:** Audio vocalization occurs strictly when you click the popped-out Speak button.")
    speech_rate = st.slider("Voice Speed (WPM)", 100, 220, 150, 10)
    tts_engine.speech_rate = speech_rate

    st.markdown("---")
    st.markdown("### 🧠 AI Recognition Engine")
    engine_choice = st.radio(
        "Active Classifier",
        options=["GRU Deep Learning (32 ISL Signs)", "Rule-Based Geometric (10 ASL Signs)"],
        index=0,
        help="Switch between the 32-class trained GRU neural network (ISL dataset) and the heuristic geometric classifier",
    )
    use_gru = "GRU" in engine_choice

    if use_gru:
        st.success("✅ **GRU Neural Network Active**\n32 Indian Sign Language classes (93.7% accuracy)")
    else:
        st.info("📐 **Rule-Based Active**\n10 ASL prototype gestures")

    st.markdown("---")
    with st.expander("📖 Supported Signs (Vocabulary Guide)"):
        if use_gru:
            gru_rec = load_gru_recognizer()
            classes = sorted(gru_rec.label_map.values())
            st.markdown(f"**Trained on {len(classes)} Indian Sign Language (ISL) Classes:**")
            badge_list = " ".join([f"`{c}`" for c in classes])
            st.markdown(badge_list)
        else:
            st.markdown("**Supported Gestures & Hand Shapes:**")
            for item in vocab_data.get("gestures", []):
                st.markdown(f"**• {item['gloss']}** ({item['category']}):")
                st.caption(f"✋ Shape: {item['hand_shape']}")
                st.caption(f"💬 Sentence: *\"{item['sample_sentence']}\"*")


# ==================== MAIN PAGE HEADER ====================
st.markdown('<div class="app-title">AI Sign-Language-to-Text & Voice Translator</div>', unsafe_allow_html=True)
st.markdown('<div class="app-subtitle">Computer Vision Hand Tracking • Landmark Sequences • Real-Time NLP • Speech Synthesis</div>', unsafe_allow_html=True)

# Architecture pipeline badge strip
classifier_chip = (
    '<span class="pipeline-chip" style="background-color: #0284c7; color: #ffffff; font-weight: 600;">4. GRU Neural Net (32 ISL)</span>'
    if use_gru
    else '<span class="pipeline-chip">4. Gesture Classifier (Rule)</span>'
)
st.markdown(
    f"""
    <div>
        <span class="pipeline-chip">1. Webcam</span> ➔ 
        <span class="pipeline-chip">2. OpenCV</span> ➔ 
        <span class="pipeline-chip">3. MediaPipe Landmarks</span> ➔ 
        {classifier_chip} ➔ 
        <span class="pipeline-chip">5. Word Sequence</span> ➔ 
        <span class="pipeline-chip">6. NLP Engine</span> ➔ 
        <span class="pipeline-chip">7. Voice TTS</span>
    </div>
    <br>
    """,
    unsafe_allow_html=True,
)

# Layout Columns
col_video, col_dashboard = st.columns([1.3, 1.0])

with col_dashboard:
    st.markdown("### 📊 Translation Live Output")

    # Metrics row
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        metric_gesture_placeholder = st.empty()
    with col_m2:
        metric_fps_placeholder = st.empty()

    # Accumulated Words Section
    st.markdown('<div class="card-label">Accumulated Words (Gloss Sequence)</div>', unsafe_allow_html=True)
    words_placeholder = st.empty()

    # Action buttons for sequence
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("🗑️ Clear All", use_container_width=True):
            st.session_state.accumulated_words = []
            st.session_state.last_sentence = ""
            st.rerun()
    with col_btn2:
        if st.button("⬅️ Undo Last", use_container_width=True):
            if st.session_state.accumulated_words:
                st.session_state.accumulated_words.pop()
                st.session_state.last_sentence = nlp_engine.gloss_to_sentence(st.session_state.accumulated_words)
                st.rerun()

    st.markdown("---")

    # Natural Language Sentence Section
    st.markdown('<div class="card-label">Synthesized Sentence (Stage 7 NLP)</div>', unsafe_allow_html=True)
    sentence_placeholder = st.empty()

    # Dynamic Popout Speak Button (Appears when NLP has formed a sentence or words are accumulated)
    tts_target = st.session_state.last_sentence or (" ".join(st.session_state.accumulated_words) if st.session_state.accumulated_words else "")
    if tts_target:
        if st.button(
            f"🔊 Click to Speak: \"{tts_target}\"",
            key="btn_popout_speak",
            type="primary",
            use_container_width=True,
            help="Click to hear the voice output for this synthesized sentence or words",
        ):
            tts_engine.speak_sentence(tts_target)
            st.toast(f"🗣️ Speaking: \"{tts_target}\"")

    st.markdown("---")
    st.markdown('<div class="card-label">Recent Recognition Log</div>', unsafe_allow_html=True)
    history_placeholder = st.empty()


# Placeholder default states
metric_gesture_placeholder.markdown(
    """
    <div class="status-card">
        <div class="card-label">Active Gesture</div>
        <div class="card-value" style="color: #64748b;">STANDBY</div>
    </div>
    """,
    unsafe_allow_html=True,
)
metric_fps_placeholder.markdown(
    """
    <div class="status-card">
        <div class="card-label">Processing FPS</div>
        <div class="card-value" style="color: #38bdf8;">--</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not st.session_state.accumulated_words:
    words_placeholder.info("Turn on 'Enable Webcam Stream' in the sidebar to begin tracking hand movements.")
else:
    badges_html = "".join([f'<span class="word-badge">{w}</span>' for w in st.session_state.accumulated_words])
    words_placeholder.markdown(f'<div style="margin-bottom: 12px;">{badges_html}</div>', unsafe_allow_html=True)

if st.session_state.last_sentence:
    sentence_placeholder.markdown(
        f"""
        <div class="status-card" style="border-left: 4px solid #00d2ff;">
            <div class="card-label">Synthesized Sentence (Stage 7 NLP)</div>
            <div style="font-size: 1.3rem; font-weight: 700; color: #ffffff;">"{st.session_state.last_sentence}"</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    sentence_placeholder.markdown(
        '<div class="status-card"><div class="card-label">Text Output</div><div style="color: #94a3b8; font-style: italic;">Awaiting gestures to form sentence...</div></div>',
        unsafe_allow_html=True,
    )

with col_video:
    st.markdown("### 📷 Live Camera Feed")
    video_placeholder = st.empty()
    stop_btn_placeholder = st.empty()

    if not st.session_state.camera_running:
        video_placeholder.image(
            np.zeros((480, 640, 3), dtype=np.uint8) + 20,
            caption="Camera is off. Click 'Enable Webcam Stream' in the sidebar to start.",
            channels="RGB",
            use_container_width=True,
        )


# ==================== WEBCAM PROCESSING LOOP ====================
if st.session_state.camera_running:
    stop_clicked = stop_btn_placeholder.button("⏹️ Stop Camera Stream", type="secondary", use_container_width=True)
    if stop_clicked:
        st.session_state.camera_running = False
        st.rerun()

    cam = Camera(camera_index=int(camera_idx), width=640, height=480, mirror=mirror_camera)
    tracker = HandTracker(
        max_num_hands=2,
        min_detection_confidence=min_detect_conf,
        min_tracking_confidence=min_track_conf,
        track_arms=track_arms,
    )
    if use_gru:
        recognizer = load_gru_recognizer()
        recognizer.debounce_frames = debounce_frames
    else:
        recognizer = GestureRecognizer(debounce_frames=debounce_frames, cooldown_seconds=1.2)
    recognizer.word_sequence = list(st.session_state.accumulated_words)

    # NLP Sentence Accumulator to gather predicted words and synthesize sentences
    accumulator = SentenceAccumulator(nlp_engine=nlp_engine, pause_threshold_seconds=1.8)
    for w in st.session_state.accumulated_words:
        accumulator.current_words.append(w)

    if not cam.start():
        st.error(f"❌ Failed to open webcam index {camera_idx}. Please check camera connection or permissions.")
        st.session_state.camera_running = False
    else:
        try:
            while st.session_state.camera_running:
                success, frame, fps = cam.read_frame()
                if not success:
                    st.warning("Webcam frame acquisition failed. Retrying...")
                    time.sleep(0.05)
                    continue

                # 1. MediaPipe Hand Tracking (Drawing hand skeleton lines and connections)
                if draw_skeletal_lines:
                    frame = tracker.find_hands(frame, draw=True)
                else:
                    tracker.find_hands(frame, draw=False)

                hands_data = tracker.get_hands_data(frame)

                if draw_box_overlays:
                    frame = tracker.draw_hand_overlays(frame, hands_data)

                # 2. Gesture Classification and Word Generation
                gesture_info = recognizer.update(hands_data)
                active_gesture = gesture_info["active_gesture"]
                confidence = gesture_info["confidence"]
                new_word_added = gesture_info["new_word_added"]

                # 3. Synchronize Sequence State & Gather Predicted Words (Silent Capture)
                if new_word_added and recognizer.word_sequence:
                    st.session_state.accumulated_words = list(recognizer.word_sequence)
                    newest_word = recognizer.word_sequence[-1]
                    accumulator.add_word(newest_word)

                    # Update history log with detected gloss (visual only, silent during signing)
                    timestamp = time.strftime("%H:%M:%S")
                    st.session_state.gesture_history.insert(0, f"{timestamp} — Detected Sign: **{newest_word}** ({int(confidence*100)}%)")
                    st.session_state.gesture_history = st.session_state.gesture_history[:8]

                # 4. Synthesize Sentence with NLP Engine
                sentence = nlp_engine.gloss_to_sentence(st.session_state.accumulated_words)
                st.session_state.last_sentence = sentence

                # Conversational pause finalization updates the sentence state
                # Voice output is given ONLY when the user clicks the popped-out Speak button
                finished_sentence = accumulator.check_pause_and_finalize()
                if finished_sentence:
                    st.session_state.last_sentence = finished_sentence

                # 5. Update UI Dashboard Elements
                gesture_color = "#00e676" if active_gesture not in ("NO HAND DETECTED", "UNKNOWN", "STANDBY", "COLLECTING FRAMES") else "#94a3b8"
                conf_display = f" ({int(confidence * 100)}%)" if confidence > 0 and active_gesture not in ("NO HAND DETECTED", "UNKNOWN", "STANDBY", "COLLECTING FRAMES") else ""
                buf_display = ""
                if use_gru and hasattr(recognizer, "sequence_buffer"):
                    buf_display = f'<div style="font-size: 0.75rem; color: #38bdf8; margin-top: 4px;">🧠 GRU Buffer: {len(recognizer.sequence_buffer)}/{recognizer.input_seq_len} frames (32 ISL)</div>'

                metric_gesture_placeholder.markdown(
                    f"""
                    <div class="status-card">
                        <div class="card-label">Active Sign</div>
                        <div class="card-value" style="color: {gesture_color};">{active_gesture}{conf_display}</div>
                        {buf_display}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                metric_fps_placeholder.markdown(
                    f"""
                    <div class="status-card">
                        <div class="card-label">Camera FPS</div>
                        <div class="card-value" style="color: #38bdf8;">{fps:.1f}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Render words badges
                if st.session_state.accumulated_words:
                    badges_html = "".join([f'<span class="word-badge">{w}</span>' for w in st.session_state.accumulated_words])
                    words_placeholder.markdown(f'<div style="margin-bottom: 12px;">{badges_html}</div>', unsafe_allow_html=True)
                else:
                    words_placeholder.markdown('<div style="color: #64748b; margin-bottom: 12px;"><i>No words in sequence yet. Sign "HELLO", "WATER", "YES", etc.</i></div>', unsafe_allow_html=True)

                # Render Sentence
                if sentence:
                    sentence_placeholder.markdown(
                        f"""
                        <div class="status-card" style="border-left: 4px solid #00d2ff;">
                            <div class="card-label">Synthesized Sentence (Stage 7 NLP)</div>
                            <div style="font-size: 1.3rem; font-weight: 700; color: #ffffff;">"{sentence}"</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    sentence_placeholder.markdown(
                        '<div class="status-card"><div class="card-label">Text Output</div><div style="color: #94a3b8; font-style: italic;">Awaiting gestures...</div></div>',
                        unsafe_allow_html=True,
                    )

                # Render History
                if st.session_state.gesture_history:
                    history_placeholder.markdown("\n".join(st.session_state.gesture_history))

                # 6. Stream WebCam Video Frame
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

                time.sleep(0.01)

        finally:
            cam.release()
            tracker.close()
