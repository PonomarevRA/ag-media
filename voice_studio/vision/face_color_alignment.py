"""Cheap eye-aligned source crop used solely by the colour-change sampler."""

import cv2
import numpy as np


def color_face_crop(frame, detection):
    """Align the eyes while preserving local changes around the brow and mouth."""
    eyes = np.asarray(detection[4:8], dtype=np.float32)
    if not np.isfinite(eyes).all():
        return None
    dx, dy = eyes[2:] - eyes[:2]
    length = float(np.hypot(dx, dy))
    height, width = frame.shape[:2]
    x, y, w, h = detection[:4]
    if length < .2 * w or dx < .68 * length or min(x, y) < 1 or x + w >= width or y + h >= height:
        return None
    a, b = 16 * dx / length**2, 16 * dy / length**2
    cx, cy = (eyes[:2] + eyes[2:]) / 2
    transform = np.array([[a, b, 24 - a * cx - b * cy], [-b, a, 18 + b * cx - a * cy]], dtype=np.float32)
    return cv2.warpAffine(frame, transform, (48, 48), borderMode=cv2.BORDER_REPLICATE)
