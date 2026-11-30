'''prepare_dataset_full.py

Prepare the Image Datas dataset for training with **all** sign classes (32 classes).

- Generates a full label map (`models/label_map_full.json`) mapping each class name to an integer index.
- Reads CSV annotations for train/valid/test.
- For each image runs MediaPipe HandLandmarker via `src.hand_tracker.HandTracker`.
- Normalizes landmarks, packs left/right hand into a 126‑dim vector.
- Creates a synthetic 30‑frame sequence (repeat with tiny Gaussian jitter).
- Saves each sequence as a ```.npy``` under ``data/raw/<split>/``.
- Writes a manifest CSV ``data/processed/<split>_manifest.csv`` containing ``filepath,label_index``.

The script overwrites existing ``.npy`` files and the full label map, making it safe to run repeatedly.
''' 

import os, csv, json, pathlib, sys
import numpy as np
import cv2

# Add project root to sys.path for imports
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))
from src.hand_tracker import HandTracker
from training.preprocess import pack_hands_features, flip_packed_features

DATA_ROOT = PROJECT_ROOT / "data" / "Image Datas"
RAW_ROOT = PROJECT_ROOT / "data" / "raw"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"
LABEL_MAP_PATH = PROJECT_ROOT / "models" / "label_map_full.json"

os.makedirs(RAW_ROOT, exist_ok=True)
os.makedirs(PROCESSED_ROOT, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Build full label map (sorted for reproducibility)
# ---------------------------------------------------------------------------
all_classes = set()
for split in ["train", "valid", "test"]:
    csv_path = DATA_ROOT / split / "_annotations.csv"
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            all_classes.add(row["class"].strip())
# Sort classes alphabetically for deterministic indices
sorted_classes = sorted(all_classes)
label_map = {cls: idx for idx, cls in enumerate(sorted_classes)}
# Write to JSON (pretty printed)
with open(LABEL_MAP_PATH, "w", encoding="utf-8") as f:
    json.dump(label_map, f, indent=2, ensure_ascii=False)
print(f"[Info] Full label map with {len(label_map)} classes written to {LABEL_MAP_PATH}")

# ---------------------------------------------------------------------------
# 2. Helper to create a synthetic sequence from a single feature vector
# ---------------------------------------------------------------------------
def make_sequence(vec, seq_len=30, jitter_std=0.001):
    seq = np.tile(vec, (seq_len, 1))
    noise = np.random.normal(scale=jitter_std, size=seq.shape)
    return seq + noise

# ---------------------------------------------------------------------------
# 3. Process each split
# ---------------------------------------------------------------------------
tracker = HandTracker(mode=True, max_num_hands=2)
for split in ["train", "valid", "test"]:
    split_dir = DATA_ROOT / split
    csv_path = split_dir / "_annotations.csv"
    raw_split_dir = RAW_ROOT / split
    os.makedirs(raw_split_dir, exist_ok=True)
    manifest_path = PROCESSED_ROOT / f"{split}_manifest.csv"
    npz_path = PROCESSED_ROOT / f"{split}_data.npz"

    all_sequences = []
    all_labels = []

    with open(csv_path, newline="", encoding="utf-8") as csvfile, \
         open(manifest_path, "w", newline="", encoding="utf-8") as manifestfile:
        reader = csv.DictReader(csvfile)
        writer = csv.writer(manifestfile)
        writer.writerow(["filepath", "label_index"])
        for idx, row in enumerate(reader):
            classname = row["class"].strip()
            label_idx = label_map.get(classname)
            img_path = split_dir / row["filename"].strip()
            if not img_path.is_file():
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            # Detect hands in static mode
            tracker.find_hands(img, draw=False)
            hands_data = tracker.get_hands_data(img)
            if not hands_data:
                continue
            # Pack features canonically (126-dim)
            packed = pack_hands_features(hands_data, num_hands=2, normalize=True)
            if packed.shape[0] != 126:
                continue

            seq = make_sequence(packed, seq_len=30)
            out_name = f"{classname}_{idx}.npy"
            out_path = raw_split_dir / out_name
            np.save(out_path, seq.astype(np.float32))
            writer.writerow([str(out_path), label_idx])
            all_sequences.append(seq)
            all_labels.append(label_idx)

            # Augment training set with mirror-flip variant
            if split == "train":
                flipped = flip_packed_features(packed)
                seq_flipped = make_sequence(flipped, seq_len=30)
                out_name_f = f"{classname}_{idx}_flip.npy"
                out_path_f = raw_split_dir / out_name_f
                np.save(out_path_f, seq_flipped.astype(np.float32))
                writer.writerow([str(out_path_f), label_idx])
                all_sequences.append(seq_flipped)
                all_labels.append(label_idx)

    np.savez_compressed(
        npz_path,
        sequences=np.asarray(all_sequences, dtype=np.float32),
        labels=np.asarray(all_labels, dtype=np.int64),
    )
    print(f"[{split}] processed {len(all_sequences)} samples – manifest at {manifest_path}, npz bundle at {npz_path}")

print("All splits processed. Dataset ready for training.")
