"""Locate and decode QR codes in one oriented image or screenshot region."""

from time import perf_counter

import cv2
import numpy as np


MAX_QR_SCAN_SIDE = 1600


def scan_qr_codes(pixels, bounds):
    """Scan a bounded crop and report QR corners in normalized source coordinates."""
    started = perf_counter()
    height, width = pixels.shape[:2]
    if min(width, height) < 12:
        return {"qrCodes": [], "qrStatus": "ok", "qrMs": 0.0}
    scale = min(1, MAX_QR_SCAN_SIDE / max(width, height))
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        pixels = cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
        height, width = pixels.shape[:2]
    codes = []
    status = "ok"
    try:
        detector = cv2.QRCodeDetector()
        if min(width, height) >= 12:
            corners, payloads = read_qr_candidates(detector, pixels)
            for index, points in enumerate(corners):
                payload = payloads[index] if index < len(payloads) else ""
                if code := qr_observation(points, payload, bounds, width, height):
                    codes.append(code)
    except cv2.error:
        status = "failed"
    codes.sort(key=lambda code: (code["box"][1], code["box"][0]))
    return {"qrCodes": codes, "qrStatus": status, "qrMs": round(1000 * (perf_counter() - started), 1)}


def read_qr_candidates(detector, image):
    """Preserve detected corners if a code contains bytes that OpenCV cannot return as text."""
    found, corners = detector.detectMulti(image)
    if found and corners is not None:
        try:
            _, payloads, _ = detector.decodeMulti(image, corners)
        except UnicodeDecodeError:
            # Retry individually so a binary QR does not discard neighboring text codes.
            payloads = [decode_qr_text(detector, image, polygon) for polygon in corners]
        return corners, payloads
    found, corners = detector.detect(image)
    if found and corners is not None:
        return corners, [decode_qr_text(detector, image, corners[0])]
    return (), ()


def decode_qr_text(detector, image, corners):
    """Return decoded UTF-8 text, or an empty string for unreadable or binary QR data."""
    try:
        text, _ = detector.decode(image, corners.reshape(1, 4, 2))
    except UnicodeDecodeError:
        return ""
    return text


def qr_observation(corners, payload, bounds, width, height):
    """Project a four-corner detection and its bounding box onto the original image."""
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        return None
    left, top, span_x, span_y = bounds
    normalized = np.clip(corners / (width, height), 0, 1)
    polygon = normalized * (span_x, span_y) + (left, top)
    origin = polygon.min(axis=0)
    x, y = origin.tolist()
    w, h = (polygon.max(axis=0) - origin).tolist()
    if w <= 0 or h <= 0:
        return None
    return {"box": [x, y, w, h], "polygon": polygon.tolist(), "text": payload or None}
