# 🎓 AI-Based Sign-Language-to-Text & Voice Translator
## Laptop Migration & Presentation Guide

This guide explains how to easily copy this project to your laptop and present it smoothly.

---

## 📁 1. Clean Project Folder Structure

Your project is completely self-contained in this single root folder:

```
IBM Project Code/
│
├── 🚀 ONE-CLICK LAUNCHERS (Double-Click to Run)
│   ├── setup_laptop.bat       <-- Run this FIRST on your laptop to set up everything
│   ├── run_app.bat            <-- Launches the Streamlit Web Application
│   └── run_standalone.bat     <-- Launches the OpenCV Desktop Tracker Application
│
├── 🧠 CORE APPLICATIONS
│   ├── app.py                 <-- Streamlit Web App (Interactive dashboard, full UI)
│   ├── standalone_tracker.py  <-- OpenCV Desktop App (High FPS, minimal HUD)
│   └── requirements.txt       <-- Complete Python dependencies list
│
├── 📂 SOURCE CODE (src/)
│   ├── camera.py              <-- OpenCV webcam capture & mirror wrapper
│   ├── hand_tracker.py        <-- MediaPipe Hand & Full-Arm (Shoulders to Fingertips)
│   ├── gesture_recognizer.py  <-- Rule-based classifier (10 ASL signs)
│   ├── gru_recognizer.py      <-- Deep Learning GRU inference engine (32 ISL signs)
│   ├── nlp_engine.py          <-- NLTK POS-tagging, ISL grammar & Transformers Seq2Seq
│   ├── tts_engine.py          <-- Offline TTS voice engine (pyttsx3 + System.Speech failover)
│   └── utils.py               <-- Visual HUD styling & mathematical utilities
│
├── 🤖 TRAINED MODELS & WEIGHTS (models/)
│   ├── gru_sign_model.keras   <-- Trained GRU Neural Network (93.2% test accuracy)
│   ├── feature_scaler.pkl     <-- StandardScaler for 126-D landmark features
│   ├── label_map.json         <-- 32-class Indian Sign Language label mapping
│   └── model_metadata.json    <-- Model architecture & performance metadata
│
├── 📦 RUNTIME ASSETS (data/)
│   ├── hand_landmarker.task   <-- MediaPipe HandLandmarker vision bundle
│   ├── pose_landmarker.task   <-- MediaPipe PoseLandmarker vision bundle (arms & shoulders)
│   ├── vocabulary.json        <-- Sign vocabulary guide & definitions
│   └── nltk_data/             <-- Offline NLTK models (punkt, averaged_perceptron_tagger)
│
├── 🧪 VERIFICATION (tests/)
│   └── test_all_modules.py    <-- Automated 10-point end-to-end verification suite
│
└── 📖 DOCUMENTATION
    ├── README_PRESENTATION.md <-- This file (Migration & Demo Guide)
    └── progress.txt           <-- Technical project handover & audit report
```

---

## 🚚 2. How to Move the Project to Your Laptop

### Recommended Transfer Method:
You can use a **USB Pen Drive**, **Google Drive**, or **OneDrive**.

> [!TIP]
> **Do NOT copy the `.venv` folder!**
> Virtual environments contain machine-specific file paths for your PC. Copying `.venv` adds over 3 GB of unnecessary transfer time and will not work on another computer.
> Instead, the `setup_laptop.bat` script will create a brand new, clean `.venv` directly on your laptop in 2-3 minutes.

### Steps to Copy:
1. On your PC, right-click the **`IBM Project Code`** folder $\rightarrow$ **Send to** $\rightarrow$ **Compressed (zipped) folder** (or select all folders **except `.venv` and `data/Image Datas`**).
2. Copy the zip file to your **USB Pen Drive** or upload to Google Drive.
3. Paste the folder onto your **Laptop** (for example, on your `Desktop` or in `Documents`).
4. **Extract** the zip file if compressed.

---

## 💻 3. Setting Up on Your Laptop (Only Takes 3 Minutes!)

### Step 1: Ensure Python is Installed on Your Laptop
1. Open PowerShell / Command Prompt on your laptop and check:
   ```cmd
   python --version
   ```
2. If Python is **not** installed:
   - Download Python 3.10, 3.11, 3.12, or 3.13 from: [https://www.python.org/downloads/](https://www.python.org/downloads/)
   - ⚠️ **VERY IMPORTANT:** During Python installation, make sure to check the box:
     $$\mathbf{[\checkmark]\ \text{Add python.exe to PATH}}$$

### Step 2: Run the One-Click Setup Script
1. Inside the `IBM Project Code` folder on your laptop, **double-click**:
   ```
   setup_laptop.bat
   ```
2. The script will automatically:
   - Create a clean virtual environment (`.venv`) on your laptop.
   - Install all required libraries (`opencv-python`, `mediapipe`, `tensorflow`, `streamlit`, `nltk`, `pyttsx3`, etc.).
   - Verify all modules and pre-trained models.

---

## 🎬 4. How to Run the Applications for Your Presentation

You have two presentation options ready:

### Option A: Streamlit Interactive Web App (Recommended for Presentation)
**Double-click `run_app.bat`**
- Opens an interactive browser interface at `http://localhost:8501`.
- **Key Features to Highlight**:
  1. **Full-Arm Tracking Toggle**: Check `Track Arms & Shoulders` to demonstrate tracking from shoulders through elbows to hands.
  2. **Active Classifier Switch**: Switch between `GRU Deep Learning (32 ISL Signs)` and `Rule-Based Geometric (10 ASL Signs)`.
  3. **Silent Word Capture**: As you sign, glosses are captured into the sequence buffer **silently** without audio chatter.
  4. **NLP Sentence Synthesis**: Shows NLTK and Transformer-based grammatical sentence formation.
  5. **Popout Speak Button**: Shows the `🔊 Click to Speak Sentence` button that appears when the sentence is ready, giving voice output **only on demand**.

### Option B: Standalone OpenCV Desktop App
**Double-click `run_standalone.bat`**
- Opens a high-FPS OpenCV camera window.
- **Controls to Show During Demo**:
  - `m` key: Switch between GRU ML Model (32 ISL) and Rule-based engine.
  - `Click on the [CLICK TO SPEAK]` button on screen (or press `'s'`): Speaks the sentence aloud.
  - `c` key: Clear accumulated words.
  - `q` key: Quit application.

---

## 🎤 5. Project Presentation Script & Talking Points

When presenting to evaluators or mentors, follow this 4-step sequence:

1. **Computer Vision & Upper-Body Tracking (MediaPipe)**:
   > *"Our system goes beyond basic hand detection. Using MediaPipe, we track both hands (21 joints each) connected through upper-body pose estimation (shoulders, elbows, and wrists) for complete arm-trajectory signing."*

2. **Deep Learning Sequence Classification (GRU Neural Net)**:
   > *"We trained a multi-layer Gated Recurrent Unit (GRU) model on 32 Indian Sign Language classes, achieving 93.2% test accuracy on dynamic 30-frame temporal sliding windows."*

3. **Natural Language Processing (NLTK & Transformers)**:
   > *"Raw signs are grammatically different from English (ISL uses Subject-Object-Verb). We integrated NLTK POS tagging and Transformer models to synthesize human-understandable English sentences from raw signs."*

4. **Speech Output (On-Demand TTS)**:
   > *"To avoid speaking intermediate broken words while signing, the system captures signs silently, synthesizes the complete sentence, and allows the user to click the popped-out Speak button to vocalize the sentence cleanly."*
