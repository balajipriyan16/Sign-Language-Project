'''prepare_dataset.py

Prepare the Image Datas dataset for the GRU training pipeline.

- Reads CSV annotations for train/valid/test splits.
- For each image runs MediaPipe HandLandmarker via the project's HandTracker.
- Normalizes landmarks and packs left/right hand features into a 126‑dim vector.
- Generates a synthetic 30‑frame sequence (repeating the same frame with tiny Gaussian jitter).
- Maps the original ISL class to the 10‑class prototype label_map (skips unmapped classes).
- Saves each sequence as a ```.npy``` under ``data/raw/<split>/``.
- Writes a manifest CSV ``data/processed/<split>_manifest.csv`` containing ``filepath,label_index``.

The script is safe to run repeatedly – it will overwrite existing ``.npy`` files.
''' 

import os, csv, json, pathlib, sys
import numpy as np
import cv2

# Project imports – adjust sys.path to locate the src package
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))
from src.hand_tracker import HandTracker
from training.preprocess import pack_hands_features, normalize_hand_landmarks

# Load the 10‑class label map (prototype) – we will only keep rows whose class is present
LABEL_MAP_PATH = PROJECT_ROOT / "models" / "label_map.json"
with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
    label_map = json.load(f)  # e.g. {"0": "HELLO", ...}
# Build reverse lookup (upper‑case for safety)
rev_label_map = {v.upper(): int(k) for k, v in label_map.items()}

DATA_ROOT = PROJECT_ROOT / "data" / "Image Datas"
RAW_ROOT = PROJECT_ROOT / "data" / "raw"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"

os.makedirs(RAW_ROOT, exist_ok=True)
os.makedirs(PROCESSED_ROOT, exist_ok=True)

# Helper to generate a synthetic sequence of length 30 from a single feature vector
def make_sequence(feature_vec, seq_len=30, jitter_std=0.001):
    # feature_vec shape (126,)
    seq = np.tile(feature_vec, (seq_len, 1))
    # Add small Gaussian noise to simulate motion – keep values in a reasonable range
    noise = np.random.normal(scale=jitter_std, size=seq.shape)
    return seq + noise

# Process each split
splits = ["train", "valid", "test"]
tracker = HandTracker(mode=False, max_num_hands=2)

for split in splits:
    split_dir = DATA_ROOT / split
    csv_path = split_dir / "_annotations.csv"
    raw_split_dir = RAW_ROOT / split
    os.makedirs(raw_split_dir, exist_ok=True)
    manifest_path = PROCESSED_ROOT / f"{split}_manifest.csv"
    with open(csv_path, newline="", encoding="utf-8") as csvfile, \
         open(manifest_path, "w", newline="", encoding="utf-8") as manifestfile:
        reader = csv.DictReader(csvfile)
        writer = csv.writer(manifestfile)
        writer.writerow(["filepath", "label_index"])
        for idx, row in enumerate(reader):
            classname = row["class"].strip()
            # Map to prototype label map (case‑insensitive)
            label_idx = rev_label_map.get(classname.upper())
            if label_idx is None:
                # Skip classes not in the 10‑class map – log for later analysis
                continue
            img_path = split_dir / row["filename"].strip()
            if not img_path.is_file():
                continue
            # Load image
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            # Run hand detection – we only need the first hand's landmarks
            tracker.find_hands(img, draw=False)
            hands_data = tracker.get_hands_data(img)
            if not hands_data:
                continue
            # Pack features (uses same logic as training pipelines)
            packed = pack_hands_features(hands_data, num_hands=2, normalize=True)
            # Ensure we have a 126‑dim vector (if only one hand detected, the other half stays zero)
            if packed.shape[0] != 126:
                # Safety fallback – skip malformed rows
                continue
            # Create synthetic 30‑frame sequence
            seq = make_sequence(packed, seq_len=30)
            # Save .npy file
            out_name = f"{classname}_{idx}.npy"
            out_path = raw_split_dir / out_name
            np.save(out_path, seq.astype(np.float32))
            # Write manifest entry
            writer.writerow([str(out_path), label_idx])
    print(f"[{split}] processed, manifest written to {manifest_path}")

print("Dataset preparation complete.")
