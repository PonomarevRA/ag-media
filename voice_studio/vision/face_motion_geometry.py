"""Measure MediaPipe face contours and expression changes without temporal state."""

from math import dist, isfinite

from voice_studio.vision.face_motion_features import FEATURES, mask_parts
from voice_studio.vision.face_motion_polygons import area, clip, contains, normalized, visible_iris
from voice_studio.vision.gaze_tracking import EYES, eye_sample, measure_gaze

# Ordered cycles from FaceLandmarksConnections. Left/right follow the viewer.
FACE = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
        400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
LIPS = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)
MOUTH = (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95)
LEFT_EYE = (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7)
RIGHT_EYE = (362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382)
PROFILE_YAW_DEG = 40


def _finite(value):
    """Accept finite numeric measurements, excluding boolean flags."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _read(points, indices, width, height, allow_clipping=False):
    """Read an ordered landmark subset in pixels. An invalid point invalidates only its subset."""
    ring = []
    for index in indices:
        if index >= len(points):
            return []
        point = points[index]
        x, y = getattr(point, "x", None), getattr(point, "y", None)
        if not (_finite(x) and _finite(y)):
            return []
        for score in (getattr(point, "visibility", None), getattr(point, "presence", None)):
            if score is not None and (not _finite(score) or score < .5):
                return []
        # Only the face oval can extend outside the frame. Reject gross outliers.
        if allow_clipping:
            if not (-1 <= x <= 2 and -1 <= y <= 2):
                return []
        elif not (0 <= x <= 1 and 0 <= y <= 1):
            return []
        ring.append((float(x) * width, float(y) * height))
    return ring


def _aperture(ring, corners):
    """Project the central lid or lip gap onto the normal of its own corner axis, in pixels."""
    quarter = len(ring) // 4
    upper, lower = ring[quarter], ring[-quarter]
    start, end = corners
    dx, dy = end[0] - start[0], end[1] - start[1]
    return ((lower[1] - upper[1]) * dx - (lower[0] - upper[0]) * dy) / dist(start, end)


def _continuous(ring, span):
    """Reject jumps between adjacent landmarks, including across the closing edge."""
    # Each arc has at least eight segments. A single step approaching half the
    # feature width is unreliable even if the rest of the contour fits the face.
    limit = span * .45
    return all(dist(ring[i - 1], point) <= limit for i, point in enumerate(ring))


def _usable_eye(eye, oval, side, warnings):
    """Filter a single eye before considering whether two supported eyes overlap."""
    if not eye:
        warnings.append(f"{side}-eye-unavailable")
        return []
    span = dist(eye[0], eye[8])
    if span < 9:
        warnings.append(f"{side}-eye-small")
        return []
    if not _continuous(eye, span) or not _supported(oval, eye):
        warnings.append(f"{side}-eye-unreliable")
        return []
    return eye


def _measure_eye(result, points, width, height, side, eye, indices, parts):
    """Add one visible eyelid opening and its independently supported iris to the result."""
    masks, metrics, warnings = result["masks"], result["metrics"], result["warnings"]
    corners = eye[0], eye[8]
    span = dist(*corners)
    openness = _aperture(eye, corners) / span
    if not -.04 <= openness <= .75:
        warnings.append(f"{side}-eye-unreliable")
        return
    metrics[f"{side}EyeOpen"] = max(0, openness)
    if openness < .04 or area(eye) < 1:
        warnings.append(f"{side}-eye-closed")
        return
    if f"{side}Eye" in parts:
        masks[f"{side}Eye"] = {"outer": normalized(eye, width, height), "holes": []}
    if abs(metrics.get("yawDeg", 0)) >= PROFILE_YAW_DEG:
        # A foreshortened mesh can predict an iris even behind a closing lid.
        warnings.append(f"{side}-iris-unavailable")
        return

    start = indices[-1]
    iris = _read(points, range(start, start + 5), width, height)
    sample = eye_sample(points, indices, width, height) if iris else None
    visible = visible_iris(eye, iris[0], iris[1:], span) if sample else []
    if not visible:
        warnings.append(f"{side}-iris-unavailable")
        return
    if f"{side}Iris" in parts:
        masks[f"{side}Iris"] = {"outer": normalized(visible, width, height), "holes": []}
    metrics[f"{side}IrisX"] = sample.horizontal
    metrics[f"{side}IrisY"] = sample.vertical


def _supported(oval, contour):
    """Require at least a quarter of a lip or eyelid contour within the projected jawline."""
    return bool(contour) and sum(contains(oval, point) for point in contour) * 4 >= len(contour)


def _measure_eyes(result, points, width, height, oval, parts):
    """Reject crossed eyes and the far eye projected onto a profile by the face mesh."""
    left = _read(points, LEFT_EYE, width, height)
    right = _read(points, RIGHT_EYE, width, height)
    yaw = result["metrics"].get("yawDeg", 0)
    # Positive yaw faces screen-right, placing the screen-right eye behind the nose.
    if abs(yaw) >= PROFILE_YAW_DEG:
        if yaw > 0:
            right = []
        else:
            left = []
        result["warnings"].append("face-profile")
    # A detached or absent eye must not invalidate its visible partner.
    left = _usable_eye(left, oval, "left", result["warnings"])
    right = _usable_eye(right, oval, "right", result["warnings"])
    if left and right and left[8][0] >= right[0][0]:
        result["warnings"].append("eyes-overlap")
        return
    for side, eye, indices in (("left", left, EYES[0]), ("right", right, EYES[1])):
        if eye:
            _measure_eye(result, points, width, height, side, eye, indices, parts)


def _measure_lips(result, points, width, height, face_span, oval, features, parts):
    """Subtract the observed mouth opening from the lip contour, retaining closure as a metric."""
    masks, metrics, warnings = result["masks"], result["metrics"], result["warnings"]
    lips = _read(points, LIPS, width, height)
    # Lips protrude beyond the projected jaw on turns. Reject a detached contour
    # but never trim the lip edge or change the mouth opening to fit that jaw.
    span = dist(lips[0], lips[10]) if lips else 0
    if span < 5 or not _continuous(lips, span) or area(lips) < 2 or not _supported(oval, lips):
        warnings.append("lips-unavailable")
        return
    corners = lips[0], lips[10]
    if "lips" in features:
        metrics["lipWidth"] = span / face_span
        metrics["lipHeight"] = _aperture(lips, corners) / face_span
    if "mouth" not in features and "lips" not in parts:
        return
    mouth = _read(points, MOUTH, width, height)
    # With an unknown inner edge even the outer lip mask would paint over the mouth.
    if (not mouth or dist(mouth[0], mouth[10]) < 1 or not _continuous(mouth, span)
            or not all(contains(lips, point) for point in mouth)):
        warnings.append("mouth-unavailable")
        return
    if "mouth" in features:
        metrics["mouthOpen"] = max(0, _aperture(mouth, corners) / span)
    if "lips" not in parts and "mouth" not in parts:
        return
    holes = []
    # A side opening can be visible while the central lip gap is subpixel.
    if area(mouth) >= max(1, dist(mouth[0], mouth[10])):
        inner = normalized(mouth, width, height)
        if "mouth" in parts:
            masks["mouth"] = {"outer": inner, "holes": []}
        if "lips" in parts:
            holes.append(inner)
    else:
        warnings.append("mouth-closed")
    if "lips" in parts:
        masks["lips"] = {"outer": normalized(lips, width, height), "holes": holes}


def _measure_gaze(result, points, width, height, pose):
    """Report a screen vector only with finite head angles and two supported iris masks."""
    if "leftIrisX" not in result["metrics"] or "rightIrisX" not in result["metrics"]:
        return
    gaze = measure_gaze(points, (0, 0, width, height), (height, width), pose)
    # The legacy API can return only an iris direction when the pose is too extreme.
    if not gaze or "screenVector" not in gaze or gaze["confidence"] < .55:
        result["warnings"].append("gaze-unreliable")
        return
    result["gaze"] = {**gaze, "estimated": True}
    result["metrics"].update(gazeYawDeg=gaze["yawDeg"], gazePitchDeg=gaze["pitchDeg"])


def _measure_orientation(result, points, width, height, pose, oval, features, parts):
    """Use pose and binocular support internally without publishing unrequested measurements."""
    metrics = result["metrics"]
    if isinstance(pose, dict) and all(_finite(pose.get(k)) for k in ("yawDeg", "pitchDeg")):
        metrics.update(yawDeg=pose["yawDeg"], pitchDeg=pose["pitchDeg"])
    else:
        result["warnings"].append("pose-unavailable")
    if "eyes" in features or ("gaze" in features and "yawDeg" in metrics):
        _measure_eyes(result, points, width, height, oval, parts)
    if "gaze" in features:
        result["gaze"] = None
        if "yawDeg" in metrics:
            _measure_gaze(result, points, width, height, pose)
    if "face" not in features:
        metrics.pop("yawDeg", None)
        metrics.pop("pitchDeg", None)
    if "eyes" not in features:
        for key in tuple(metrics):
            if key.startswith(("left", "right")):
                del metrics[key]


def measure_face(points, width, height, pose=None, *, features=None, detail="polygons", parts=None):
    """Measure one MediaPipe face in the full oriented frame or return None for an invalid oval.

    points are normalized x/y landmarks in MediaPipe order. width and height are
    pixel dimensions. Optional pose supplies yawDeg and pitchDeg. Box and mask
    coordinates use frame fractions. Eye and mouth gaps use their own widths,
    lip dimensions use face width, and iris offsets follow gaze_tracking.eye_sample.
    features selects measurement groups. detail="metrics" suppresses polygons,
    parts limits them further. Only observed selected metrics participate in motion.
    """
    if points is None or not all(type(size) is int and size > 0 for size in (width, height)):
        return None
    oval = _read(points, FACE, width, height, allow_clipping=True)
    if not oval or area(oval) <= 0:
        return None
    face_span = dist(oval[8], oval[28])
    if face_span < 12 or not _continuous(oval, face_span):
        return None
    warnings = []
    if any(not (0 <= x <= width and 0 <= y <= height) for x, y in oval):
        warnings.append("face-clipped")
        oval = clip(oval, [(0, 0), (width, 0), (width, height), (0, height)])
    if area(oval) < 64:
        return None
    # Tracking always needs the box, even when no mask is requested.
    xs, ys = zip(*oval)
    x, y = round(min(xs) / width, 6), round(min(ys) / height, 6)
    w, h = round(max(xs) / width - x, 6), round(max(ys) / height - y, 6)
    if min(w * width, h * height) < 8:
        return None
    features = FEATURES if features is None else features
    parts = [] if detail == "metrics" else mask_parts(features, parts)
    metrics = {}
    result = {"box": [x, y, w, h], "masks": {}, "metrics": metrics, "warnings": warnings}
    if "face" in features:
        metrics.update(faceCenterX=x + w / 2, faceCenterY=y + h / 2, faceWidth=w, faceHeight=h)
    if "face" in parts:
        result["masks"]["face"] = {"outer": normalized(oval, width, height), "holes": []}
    if "lips" in features or "mouth" in features:
        _measure_lips(result, points, width, height, face_span, oval, features, parts)
    if "eyes" in features or "gaze" in features or "face" in features:
        _measure_orientation(result, points, width, height, pose, oval, features, parts)
    result["metrics"] = {name: round(value, 6) for name, value in metrics.items()}
    return result


def motion_delta(previous, current):
    """Subtract paired face metrics in their original units, without inferring time or identity."""
    before = (previous or {}).get("metrics", {})
    after = (current or {}).get("metrics", {})
    changes = {}
    for name, value in after.items():
        if _finite(value) and _finite(before.get(name)):
            changes[name] = round(value - before[name], 6)
    return changes
