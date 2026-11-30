"""
Project: AI-Based Sign-Language-to-Text and Voice Translator
Module: Camera Capture & Video Acquisition
File: Project Code/src/camera.py

Handles webcam acquisition using OpenCV, camera configuration,
horizontal mirroring, and real-time FPS calculation.
"""

import time
import cv2


class Camera:
    """
    Manages OpenCV video capture stream for webcam input.
    """

    def __init__(self, camera_index=0, width=640, height=480, mirror=True):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.mirror = mirror
        self.cap = None

        # FPS calculation tracking
        self.prev_time = time.time()
        self.fps = 0.0

    def start(self) -> bool:
        """
        Initializes and opens the webcam capture stream.
        Tries multiple backends (DirectShow, MSMF, Default) for maximum Windows compatibility.
        Returns True if successful, False otherwise.
        """
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if hasattr(cv2, "CAP_MSMF") else [cv2.CAP_DSHOW, cv2.CAP_ANY]
        for backend in backends:
            try:
                cap = cv2.VideoCapture(self.camera_index, backend)
                if cap is not None and cap.isOpened():
                    self.cap = cap
                    break
            except Exception:
                continue

        if self.cap is None or not self.cap.isOpened():
            # Final attempt without backend flag
            try:
                self.cap = cv2.VideoCapture(self.camera_index)
            except Exception:
                pass

        if self.cap is None or not self.cap.isOpened():
            return False

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.prev_time = time.time()
        return True

    def read_frame(self):
        """
        Reads a frame from the webcam.
        Returns (success: bool, frame: np.ndarray, fps: float).
        """
        if self.cap is None or not self.cap.isOpened():
            return False, None, 0.0

        success, frame = self.cap.read()
        if not success or frame is None:
            return False, None, 0.0

        # Mirror horizontally so movement aligns naturally with the user's hands
        if self.mirror:
            frame = cv2.flip(frame, 1)

        # Update FPS calculation
        current_time = time.time()
        time_diff = current_time - self.prev_time
        if time_diff > 0:
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / time_diff)
        self.prev_time = current_time

        return True, frame, self.fps

    def release(self):
        """Releases the camera hardware resource."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
