"""
Project: AI-Based Sign-Language-to-Text and Voice Translator
Module: Utility Functions and Geometry Helpers
File: Project Code/src/utils.py

Provides mathematical helpers for landmark distance/angle calculation,
visual styling overlays, and HUD drawing.
"""

import math
import numpy as np
import cv2

# Color Palette (BGR for OpenCV)
COLOR_PRIMARY_CYAN = (255, 215, 0)      # Neon Cyan/Sky
COLOR_ACCENT_GREEN = (0, 230, 118)      # Vivid Green
COLOR_ACCENT_ORANGE = (30, 144, 255)    # Coral / Orange-Yellow
COLOR_ALERT_RED = (71, 71, 244)         # Soft Red
COLOR_TEXT_WHITE = (255, 255, 255)      # White
COLOR_DARK_BG = (28, 28, 30)            # Dark slate


def calculate_distance_2d(p1, p2) -> float:
    """Calculates Euclidean distance between two 2D points (x, y)."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def calculate_distance_3d(p1, p2) -> float:
    """Calculates Euclidean distance between two 3D points (x, y, z)."""
    return math.sqrt(
        (p1[0] - p2[0]) ** 2 +
        (p1[1] - p2[1]) ** 2 +
        (p1[2] - p2[2]) ** 2
    )


def calculate_angle_3pts(a, b, c) -> float:
    """
    Calculates angle at joint b given points a, b, c (in degrees).
    b is the vertex.
    """
    ba = np.array([a[0] - b[0], a[1] - b[1]])
    bc = np.array([c[0] - b[0], c[1] - b[1]])

    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-7)
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    angle = np.degrees(np.arccos(cosine_angle))
    return float(angle)


def draw_styled_box(image, pt1, pt2, color=COLOR_ACCENT_GREEN, thickness=2, corner_len=15):
    """
    Draws a sleek bounding box with modern corner brackets around the detected hand.
    """
    x1, y1 = pt1
    x2, y2 = pt2

    # Subtle main rectangle
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)

    # Corner brackets for tech aesthetic
    # Top-Left
    cv2.line(image, (x1, y1), (x1 + corner_len, y1), color, thickness)
    cv2.line(image, (x1, y1), (x1, y1 + corner_len), color, thickness)

    # Top-Right
    cv2.line(image, (x2, y1), (x2 - corner_len, y1), color, thickness)
    cv2.line(image, (x2, y1), (x2, y1 + corner_len), color, thickness)

    # Bottom-Left
    cv2.line(image, (x1, y2), (x1 + corner_len, y2), color, thickness)
    cv2.line(image, (x1, y2), (x1, y2 - corner_len), color, thickness)

    # Bottom-Right
    cv2.line(image, (x2, y2), (x2 - corner_len, y2), color, thickness)
    cv2.line(image, (x2, y2), (x2, y2 - corner_len), color, thickness)


def draw_hud_header(image, title="AI SIGN TRANSLATOR", subtitle="Real-time Landmark Tracking"):
    """
    Renders an elegant HUD header at top of the frame.
    """
    h, w, _ = image.shape
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (w, 55), COLOR_DARK_BG, -1)
    cv2.addWeighted(overlay, 0.75, image, 0.25, 0, image)

    cv2.putText(image, title, (20, 32), cv2.FONT_HERSHEY_DUPLEX, 0.75, COLOR_PRIMARY_CYAN, 2, cv2.LINE_AA)
    cv2.putText(image, subtitle, (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1, cv2.LINE_AA)


def draw_status_badge(image, text, position=(20, 90), bg_color=(40, 40, 40), text_color=(255, 255, 255)):
    """
    Draws a rounded badge with text on the image.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = position

    overlay = image.copy()
    pad = 8
    cv2.rectangle(
        overlay,
        (x - pad, y - text_h - pad),
        (x + text_w + pad, y + pad),
        bg_color,
        -1
    )
    cv2.addWeighted(overlay, 0.8, image, 0.2, 0, image)
    cv2.putText(image, text, (x, y), font, scale, text_color, thickness, cv2.LINE_AA)
