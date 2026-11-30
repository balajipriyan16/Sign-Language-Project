"""
Project: AI-Based Sign-Language-to-Text and Voice Translator
Module: Hand Landmark Tracking & MediaPipe Integration
File: Project Code/src/hand_tracker.py

Extracts 21 3D landmarks per hand using Google MediaPipe.
Renders smoothed, semi-transparent landmark skeletal lines, connection joints,
bounding boxes, and analyzes finger extension status.
"""

from typing import List, Tuple, Dict, Any, Optional
import os
import time
import urllib.request
import cv2
import numpy as np
import mediapipe as mp

from .utils import draw_styled_box, COLOR_ACCENT_GREEN, COLOR_PRIMARY_CYAN


class HandTracker:
    """
    Tracks hand landmarks using MediaPipe Hands solution or Tasks API.
    Supports Python 3.10, 3.11, 3.12, and 3.13+.
    Includes EMA temporal smoothing, short-gap persistence, and 60% opacity overlays.
    """

    # Landmark indices for fingertips and base joints
    FINGERTIP_IDS = [4, 8, 12, 16, 20]
    FINGER_PIP_IDS = [2, 6, 10, 14, 18]

    # Overlay opacity: 60% opaque (40% transparency reduction from 100% solid)
    OVERLAY_ALPHA = 0.60

    def __init__(
        self,
        mode: bool = False,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.55,
        min_tracking_confidence: float = 0.50,
        track_arms: bool = True,
        smoothing_alpha: float = 0.55,
        max_missing_frames: int = 5,
    ):
        self.mode = mode
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.track_arms = track_arms
        self.smoothing_alpha = smoothing_alpha
        self.max_missing_frames = max_missing_frames

        # Determine if mp.solutions exists (Python 3.10 - 3.12) or mp.tasks (Python 3.13+)
        self.use_tasks = not (hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"))

        self.landmarker = None
        self.pose_landmarker = None
        self.hands = None
        self.pose = None
        self._last_timestamp_ms = 0

        if not self.use_tasks:
            # MediaPipe Solutions API
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=self.mode,
                max_num_hands=self.max_num_hands,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            if self.track_arms and hasattr(mp.solutions, "pose"):
                self.pose = mp.solutions.pose.Pose(
                    static_image_mode=self.mode,
                    min_detection_confidence=self.min_detection_confidence,
                    min_tracking_confidence=self.min_tracking_confidence,
                )
            self.mp_draw = mp.solutions.drawing_utils
            self.mp_drawing_styles = mp.solutions.drawing_styles
        else:
            # MediaPipe Tasks Vision API (Python 3.13+)
            model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
            os.makedirs(model_dir, exist_ok=True)
            hand_model_path = os.path.join(model_dir, "hand_landmarker.task")
            pose_model_path = os.path.join(model_dir, "pose_landmarker.task")

            if not os.path.exists(hand_model_path):
                print(f"[*] Hand landmarker model not found. Downloading to {hand_model_path}...")
                model_url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
                urllib.request.urlretrieve(model_url, hand_model_path)
                print("[+] Hand landmarker model downloaded successfully!")

            running_mode = (
                mp.tasks.vision.RunningMode.IMAGE
                if self.mode
                else mp.tasks.vision.RunningMode.VIDEO
            )

            base_hand_options = mp.tasks.BaseOptions(model_asset_path=hand_model_path)
            hand_options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=base_hand_options,
                running_mode=running_mode,
                num_hands=self.max_num_hands,
                min_hand_detection_confidence=self.min_detection_confidence,
                min_hand_presence_confidence=max(0.40, self.min_detection_confidence - 0.15),
                min_tracking_confidence=max(0.40, self.min_tracking_confidence - 0.10),
            )
            self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(hand_options)

            # Initialize Pose Landmarker for Shoulder & Arm Tracking
            if self.track_arms and os.path.exists(pose_model_path):
                try:
                    base_pose_options = mp.tasks.BaseOptions(model_asset_path=pose_model_path)
                    pose_options = mp.tasks.vision.PoseLandmarkerOptions(
                        base_options=base_pose_options,
                        running_mode=running_mode,
                        min_pose_detection_confidence=max(0.45, self.min_detection_confidence - 0.10),
                        min_pose_presence_confidence=max(0.40, self.min_detection_confidence - 0.15),
                        min_tracking_confidence=max(0.40, self.min_tracking_confidence - 0.10),
                    )
                    self.pose_landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(pose_options)
                except Exception as exc:
                    print(f"[Warning] Could not initialize PoseLandmarker: {exc}")
                    self.pose_landmarker = None

        self.results = None
        self.pose_results = None
        self.last_arm_landmarks: Dict[str, Tuple[int, int]] = {}

        # Temporal smoothing & persistence state
        self._smoothed_hands: Dict[str, np.ndarray] = {}
        self._smoothed_hand_meta: Dict[str, Tuple[str, float]] = {}
        self._hand_missing_counts: Dict[str, int] = {}
        self._active_hand_keys: List[str] = []

        self._smoothed_pose: Optional[Dict[int, Tuple[float, float]]] = None
        self._pose_missing_count: int = 0

    def _next_timestamp_ms(self) -> int:
        ts = int(time.monotonic() * 1000)
        if ts <= self._last_timestamp_ms:
            ts = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts
        return ts

    def _smooth_hand_landmarks(
        self,
        raw_hands: List[Tuple[str, float, np.ndarray]],
    ) -> List[Tuple[str, str, float, np.ndarray, int]]:
        """
        Applies EMA smoothing to detected hand landmarks and holds lost hands
        for up to `self.max_missing_frames` to eliminate flickering/cutting.
        Returns list of (key, label, score, smoothed_coords[21, 3], missing_age).
        """
        if self.mode:
            # Static image mode: clear any cross-image cached state to prevent landmark contamination
            self._smoothed_hands.clear()
            self._smoothed_hand_meta.clear()
            self._hand_missing_counts.clear()

        seen_keys = set()
        for idx, (label, score, coords) in enumerate(raw_hands):
            key = f"{label}_{idx}" if label in seen_keys else label
            # Avoid key collision if two hands report the same label
            if key in seen_keys:
                key = f"hand_{idx}"
            seen_keys.add(key)

            if key in self._smoothed_hands:
                prev = self._smoothed_hands[key]
                # If hand jumped very far (e.g. re-entered frame), snap instead of lagging
                wrist_dist = float(np.linalg.norm(coords[0, :2] - prev[0, :2]))
                if wrist_dist > 0.25:
                    smoothed = coords
                else:
                    a = self.smoothing_alpha
                    smoothed = a * coords + (1.0 - a) * prev
            else:
                smoothed = coords

            self._smoothed_hands[key] = smoothed
            self._smoothed_hand_meta[key] = (label, score)
            self._hand_missing_counts[key] = 0

        # Age out any hands not seen in this frame
        expired = []
        for key in list(self._smoothed_hands.keys()):
            if key not in seen_keys:
                self._hand_missing_counts[key] = self._hand_missing_counts.get(key, 0) + 1
                if self._hand_missing_counts[key] > self.max_missing_frames:
                    expired.append(key)

        for key in expired:
            self._smoothed_hands.pop(key, None)
            self._smoothed_hand_meta.pop(key, None)
            self._hand_missing_counts.pop(key, None)

        output = []
        for key, coords in self._smoothed_hands.items():
            label, score = self._smoothed_hand_meta.get(key, ("Hand", 1.0))
            age = self._hand_missing_counts.get(key, 0)
            output.append((key, label, score, coords, age))
        self._active_hand_keys = [item[0] for item in output]
        return output

    def _extract_raw_hands(self) -> List[Tuple[str, float, np.ndarray]]:
        """Normalizes raw MediaPipe hand results into [(label, score, ndarray(21,3))]."""
        raw_hands: List[Tuple[str, float, np.ndarray]] = []
        if not self.results:
            return raw_hands

        if not self.use_tasks:
            if not self.results.multi_hand_landmarks:
                return raw_hands
            for idx, hand_landmarks in enumerate(self.results.multi_hand_landmarks):
                label = "Hand"
                score = 1.0
                if self.results.multi_handedness and len(self.results.multi_handedness) > idx:
                    info = self.results.multi_handedness[idx].classification[0]
                    label = info.label
                    score = info.score
                coords = np.array([(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark], dtype=np.float32)
                raw_hands.append((label, score, coords))
        else:
            if not self.results.hand_landmarks:
                return raw_hands
            for idx, hand_landmarks in enumerate(self.results.hand_landmarks):
                label = "Hand"
                score = 1.0
                if self.results.handedness and len(self.results.handedness) > idx:
                    info = self.results.handedness[idx][0]
                    label = getattr(info, "category_name", getattr(info, "label", "Hand"))
                    score = getattr(info, "score", 1.0)
                coords = np.array([(lm.x, lm.y, lm.z) for lm in hand_landmarks], dtype=np.float32)
                raw_hands.append((label, score, coords))

        return raw_hands

    def _get_hand_connections(self) -> List[Tuple[int, int]]:
        if not self.use_tasks:
            return list(self.mp_hands.HAND_CONNECTIONS)
        return [(c.start, c.end) for c in mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS]

    def find_hands(self, frame: np.ndarray, draw: bool = True) -> np.ndarray:
        """
        Processes frame through MediaPipe Hand and Pose tracking,
        rendering smoothed arm & hand skeletal chains at 60% opacity (40% transparency).
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape
        self.last_arm_landmarks = {}

        # ---------------- 1. RUN DETECTION ----------------
        if not self.use_tasks:
            rgb_frame.flags.writeable = False
            self.results = self.hands.process(rgb_frame)
            if self.pose:
                self.pose_results = self.pose.process(rgb_frame)
            rgb_frame.flags.writeable = True
        else:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            if self.mode:
                self.results = self.landmarker.detect(mp_image)
                if self.pose_landmarker:
                    try:
                        self.pose_results = self.pose_landmarker.detect(mp_image)
                    except Exception:
                        self.pose_results = None
            else:
                ts = self._next_timestamp_ms()
                self.results = self.landmarker.detect_for_video(mp_image, ts)
                if self.pose_landmarker:
                    try:
                        self.pose_results = self.pose_landmarker.detect_for_video(mp_image, ts)
                    except Exception:
                        self.pose_results = None

        # ---------------- 2. SMOOTH LANDMARKS ----------------
        raw_hands = self._extract_raw_hands()
        smoothed_hands = self._smooth_hand_landmarks(raw_hands)

        pose_lms = None
        if self.pose_results:
            if not self.use_tasks and self.pose_results.pose_landmarks:
                pose_lms = self.pose_results.pose_landmarks.landmark
            elif self.use_tasks and self.pose_results.pose_landmarks:
                pose_lms = self.pose_results.pose_landmarks[0]

        smoothed_pose = self._smooth_pose_landmarks(pose_lms)

        if not draw:
            return frame

        # ---------------- 3. DRAW ON OVERLAY & BLEND (60% OPACITY) ----------------
        has_anything_to_draw = bool(smoothed_hands) or bool(smoothed_pose)
        if not has_anything_to_draw:
            return frame

        overlay = frame.copy()

        # Draw upper-body arm & shoulder skeleton
        if smoothed_pose:
            self._draw_arm_skeleton(overlay, smoothed_pose, w, h)

        # Draw smoothed hand skeletons & joint points
        connections = self._get_hand_connections()
        for _key, _label, _score, coords, age in smoothed_hands:
            # Draw skeletal connection lines
            for start_idx, end_idx in connections:
                x1 = int(np.clip(coords[start_idx, 0] * w, 0, w - 1))
                y1 = int(np.clip(coords[start_idx, 1] * h, 0, h - 1))
                x2 = int(np.clip(coords[end_idx, 0] * w, 0, w - 1))
                y2 = int(np.clip(coords[end_idx, 1] * h, 0, h - 1))
                cv2.line(overlay, (x1, y1), (x2, y2), (0, 230, 118), 2, cv2.LINE_AA)

            # Draw hand joint nodes (fingertips slightly larger for clarity)
            for lm_idx, (lx, ly, _lz) in enumerate(coords):
                cx = int(np.clip(lx * w, 0, w - 1))
                cy = int(np.clip(ly * h, 0, h - 1))
                radius = 5 if lm_idx in self.FINGERTIP_IDS else 3
                cv2.circle(overlay, (cx, cy), radius, (0, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(overlay, (cx, cy), radius + 1, (0, 140, 140), 1, cv2.LINE_AA)

            # Connect pose wrist to hand base (wrist landmark 0) for unbroken visual chain
            hw_x = int(np.clip(coords[0, 0] * w, 0, w - 1))
            hw_y = int(np.clip(coords[0, 1] * h, 0, h - 1))
            best_wrist = None
            best_dist = (w * 0.22) ** 2
            for side in ("left_wrist", "right_wrist"):
                if side in self.last_arm_landmarks:
                    pw_x, pw_y = self.last_arm_landmarks[side]
                    dist_sq = (hw_x - pw_x) ** 2 + (hw_y - pw_y) ** 2
                    if dist_sq < best_dist:
                        best_dist = dist_sq
                        best_wrist = (pw_x, pw_y)
            if best_wrist is not None:
                cv2.line(overlay, best_wrist, (hw_x, hw_y), (0, 210, 255), 2, cv2.LINE_AA)

        # Blend overlay at 60% opacity (40% transparency reduction)
        cv2.addWeighted(overlay, self.OVERLAY_ALPHA, frame, 1.0 - self.OVERLAY_ALPHA, 0, dst=frame)
        return frame

    def _smooth_pose_landmarks(self, plms: Any) -> Optional[Dict[int, Tuple[float, float]]]:
        """Extracts and EMA-smooths upper-body pose landmarks (11-16) with short-gap persistence."""
        arm_indices = (11, 12, 13, 14, 15, 16)
        if plms is not None:
            current: Dict[int, Tuple[float, float]] = {}
            for idx in arm_indices:
                lm = plms[idx]
                vis = getattr(lm, "visibility", None)
                pres = getattr(lm, "presence", None)
                conf = max(
                    vis if vis is not None else 1.0,
                    pres if pres is not None else 1.0,
                )
                if conf >= 0.30 and -0.1 <= lm.x <= 1.1 and -0.1 <= lm.y <= 1.1:
                    current[idx] = (float(lm.x), float(lm.y))

            if current:
                if self._smoothed_pose is None:
                    self._smoothed_pose = current
                else:
                    a = max(0.35, self.smoothing_alpha - 0.1)
                    merged: Dict[int, Tuple[float, float]] = {}
                    for idx, (nx, ny) in current.items():
                        if idx in self._smoothed_pose:
                            px, py = self._smoothed_pose[idx]
                            merged[idx] = (a * nx + (1.0 - a) * px, a * ny + (1.0 - a) * py)
                        else:
                            merged[idx] = (nx, ny)
                    self._smoothed_pose = merged
                self._pose_missing_count = 0
                return self._smoothed_pose

        # Grace period on transient pose drop
        if self._smoothed_pose is not None:
            self._pose_missing_count += 1
            if self._pose_missing_count <= self.max_missing_frames:
                return self._smoothed_pose
            self._smoothed_pose = None
        return None

    def _draw_arm_skeleton(
        self,
        frame: np.ndarray,
        smoothed_pose: Dict[int, Tuple[float, float]],
        w: int,
        h: int,
    ) -> None:
        """
        Draws upper-body skeletal connections from shoulders through elbows to wrists.
        Pose Landmark Indices:
          11: Left Shoulder,  12: Right Shoulder
          13: Left Elbow,     14: Right Elbow
          15: Left Wrist,     16: Right Wrist
        """
        def get_pt(idx: int) -> Optional[Tuple[int, int]]:
            if idx not in smoothed_pose:
                return None
            nx, ny = smoothed_pose[idx]
            return (int(np.clip(nx * w, 0, w - 1)), int(np.clip(ny * h, 0, h - 1)))

        ls = get_pt(11)  # Left Shoulder
        rs = get_pt(12)  # Right Shoulder
        le = get_pt(13)  # Left Elbow
        re = get_pt(14)  # Right Elbow
        lw = get_pt(15)  # Left Wrist
        rw = get_pt(16)  # Right Wrist

        # Record wrist coordinates for hand bridging
        if lw:
            self.last_arm_landmarks["left_wrist"] = lw
        if rw:
            self.last_arm_landmarks["right_wrist"] = rw

        # Colors (BGR)
        color_arm_line = (0, 210, 255)         # Cyan arm bones
        color_shoulder_bridge = (56, 189, 248) # Light blue bridge
        color_shoulder_joint = (0, 255, 255)   # Yellow shoulder joint
        color_elbow_joint = (0, 165, 255)      # Orange elbow joint
        color_wrist_joint = (0, 230, 118)      # Green wrist joint

        # Shoulder-to-Shoulder Bridge
        if ls and rs:
            cv2.line(frame, ls, rs, color_shoulder_bridge, 2, cv2.LINE_AA)

        # Left Arm: Shoulder -> Elbow -> Wrist
        if ls and le:
            cv2.line(frame, ls, le, color_arm_line, 3, cv2.LINE_AA)
        if le and lw:
            cv2.line(frame, le, lw, color_arm_line, 3, cv2.LINE_AA)

        # Right Arm: Shoulder -> Elbow -> Wrist
        if rs and re:
            cv2.line(frame, rs, re, color_arm_line, 3, cv2.LINE_AA)
        if re and rw:
            cv2.line(frame, re, rw, color_arm_line, 3, cv2.LINE_AA)

        # Highlight Joints
        for pt, col, r in (
            (ls, color_shoulder_joint, 6), (rs, color_shoulder_joint, 6),
            (le, color_elbow_joint, 5), (re, color_elbow_joint, 5),
            (lw, color_wrist_joint, 5), (rw, color_wrist_joint, 5),
        ):
            if pt:
                cv2.circle(frame, pt, r, col, -1, cv2.LINE_AA)
                cv2.circle(frame, pt, r + 2, (255, 255, 255), 1, cv2.LINE_AA)

    def get_hands_data(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Extracts structured, temporally smoothed data for all detected hands
        (including up to 2 frames of short-gap persistence so recognition stays smooth).
        """
        hands_data = []
        if not self._smoothed_hands:
            return hands_data

        h, w, _ = frame.shape
        idx = 0

        for key in self._active_hand_keys:
            if key not in self._smoothed_hands:
                continue
            # Only feed recognition with hands seen recently (<= 2 missing frames)
            if self._hand_missing_counts.get(key, 0) > 2:
                continue

            coords = self._smoothed_hands[key]
            handedness_label, confidence_score = self._smoothed_hand_meta.get(key, ("Hand", 1.0))

            norm_coords = [(float(lx), float(ly), float(lz)) for lx, ly, lz in coords]
            pixel_coords = []
            x_pixels = []
            y_pixels = []

            for lx, ly, lz in norm_coords:
                px = int(np.clip(lx * w, 0, w - 1))
                py = int(np.clip(ly * h, 0, h - 1))
                x_pixels.append(px)
                y_pixels.append(py)
                pixel_coords.append((px, py, lz))

            pad = 20
            x1 = max(0, min(x_pixels) - pad)
            y1 = max(0, min(y_pixels) - pad)
            x2 = min(w, max(x_pixels) + pad)
            y2 = min(h, max(y_pixels) + pad)

            finger_status = self._evaluate_fingers(norm_coords, handedness_label)
            feature_vector = coords.flatten()

            hands_data.append({
                "hand_index": idx,
                "label": handedness_label,
                "score": confidence_score,
                "landmarks_norm": norm_coords,
                "landmarks_pixel": pixel_coords,
                "bbox": (x1, y1, x2, y2),
                "finger_status": finger_status,
                "feature_vector": feature_vector,
            })
            idx += 1

        return hands_data

    def _evaluate_fingers(self, lm_norm: List[Tuple[float, float, float]], handedness: str) -> List[bool]:
        """
        Determines which of the 5 fingers are extended vs curled.
        Returns: [thumb, index, middle, ring, pinky] (True = extended, False = closed).
        Uses distance-based and relative joint vectors for robust rotation-invariant tracking.
        """
        fingers = []

        # Thumb: Compare distance from thumb tip (4) to middle MCP (9) vs thumb base MCP (2) to middle MCP (9)
        dist_thumb_tip_mcp9 = ((lm_norm[4][0] - lm_norm[9][0]) ** 2 + (lm_norm[4][1] - lm_norm[9][1]) ** 2) ** 0.5
        dist_thumb_base_mcp9 = ((lm_norm[2][0] - lm_norm[9][0]) ** 2 + (lm_norm[2][1] - lm_norm[9][1]) ** 2) ** 0.5

        thumb_extended = dist_thumb_tip_mcp9 > (dist_thumb_base_mcp9 * 1.1)
        fingers.append(thumb_extended)

        # 4 Fingers: Index (8), Middle (12), Ring (16), Pinky (20)
        tip_indices = [8, 12, 16, 20]
        pip_indices = [6, 10, 14, 18]

        wrist = lm_norm[0]

        for tip, pip in zip(tip_indices, pip_indices):
            tip_pt = lm_norm[tip]
            pip_pt = lm_norm[pip]

            dist_tip_wrist = ((tip_pt[0] - wrist[0]) ** 2 + (tip_pt[1] - wrist[1]) ** 2) ** 0.5
            dist_pip_wrist = ((pip_pt[0] - wrist[0]) ** 2 + (pip_pt[1] - wrist[1]) ** 2) ** 0.5

            is_extended = (tip_pt[1] < pip_pt[1]) or (dist_tip_wrist > dist_pip_wrist * 1.1)
            fingers.append(is_extended)

        return fingers

    def draw_hand_overlays(self, frame: np.ndarray, hands_data: List[Dict[str, Any]]) -> np.ndarray:
        """
        Draws sleek tech bounding boxes and hand label badges at 60% opacity (40% transparency).
        """
        if not hands_data:
            return frame

        overlay = frame.copy()
        for hand in hands_data:
            x1, y1, x2, y2 = hand["bbox"]
            label = hand["label"]
            score = hand["score"]

            draw_styled_box(overlay, (x1, y1), (x2, y2), color=COLOR_ACCENT_GREEN, thickness=2)

            tag = f"{label} ({int(score * 100)}%)"
            tag_y1 = max(0, y1 - 22)
            cv2.rectangle(overlay, (x1, tag_y1), (x1 + 120, y1), (30, 30, 30), -1)
            cv2.putText(
                overlay, tag, (x1 + 5, max(12, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_PRIMARY_CYAN, 1, cv2.LINE_AA
            )

        cv2.addWeighted(overlay, self.OVERLAY_ALPHA, frame, 1.0 - self.OVERLAY_ALPHA, 0, dst=frame)
        return frame

    def close(self):
        """Releases MediaPipe resources."""
        if hasattr(self, "hands") and self.hands:
            try:
                self.hands.close()
            except Exception:
                pass
        if hasattr(self, "pose") and self.pose:
            try:
                self.pose.close()
            except Exception:
                pass
        if hasattr(self, "landmarker") and self.landmarker:
            try:
                self.landmarker.close()
            except Exception:
                pass
        if hasattr(self, "pose_landmarker") and self.pose_landmarker:
            try:
                self.pose_landmarker.close()
            except Exception:
                pass
