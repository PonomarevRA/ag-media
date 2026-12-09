"""Estimate screen-relative gaze and stabilize exact visible-track samples."""

from bisect import bisect_right
from math import cos, hypot, isfinite, radians, sin
from typing import NamedTuple

from voice_studio.vision.head_pose import pose_angles

EYES = ((33, 133, 159, 145, 468), (362, 263, 386, 374, 473))
MAX_SAMPLE_GAP_MS = 600


class EyeSample(NamedTuple):
    """Iris offsets in an eye-local frame and crop-pixel geometry."""

    horizontal: float
    vertical: float
    openness: float
    span: float
    axis: tuple
    center: tuple


def eye_sample(points, indices, width, height):
    """Reject tiny, blinking, and implausible eyes before projecting the iris."""
    locations = [(points[index].x * width, points[index].y * height) for index in indices]
    if not all(isfinite(value) for point in locations for value in point):
        return None
    start, end, upper, lower, iris = locations
    dx, dy = end[0] - start[0], end[1] - start[1]
    span = hypot(dx, dy)
    if span < 9 or dx < span * .40:
        return None
    ux, uy = dx / span, dy / span
    aperture = (lower[1] - upper[1]) * ux - (lower[0] - upper[0]) * uy
    if not .12 <= aperture / span <= .75:
        return None
    lid_x, lid_y = (upper[0] + lower[0]) / 2, (upper[1] + lower[1]) / 2
    across = ((iris[0] - start[0]) * ux + (iris[1] - start[1]) * uy) / span
    down = ((iris[1] - lid_y) * ux - (iris[0] - lid_x) * uy) / aperture
    if not (.17 <= across <= .83 and abs(down) <= .58):
        return None
    center = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
    return EyeSample(across, down, aperture / span, span, (ux, uy), center)


def iris_direction(fraction):
    """Keep the three existing eye-relative categories for saved reports and clients."""
    return "left" if fraction < .4 else "right" if fraction > .6 else "center"


def gaze_angles(yaw, pitch):
    """Project estimated angles into a display-plane direction with +y down."""
    yaw_out, pitch_out = round(yaw, 1), round(pitch, 1)
    azimuth, elevation = radians(yaw_out), radians(pitch_out)
    return {"yawDeg": yaw_out, "pitchDeg": pitch_out,
            "screenVector": [round(sin(azimuth), 5), round(-cos(azimuth) * sin(elevation), 5)]}


def measure_gaze(points, crop, image_shape, pose):
    """Combine open, agreeing binocular landmarks with the measured head orientation."""
    if len(points) < 478:
        return None
    x, y, right, bottom = crop
    samples = [eye_sample(points, indices, right - x, bottom - y) for indices in EYES]
    left, right_eye = samples
    if left is None or right_eye is None:
        return None
    horizontal_error = abs(left.horizontal - right_eye.horizontal)
    vertical_error = abs(left.vertical - right_eye.vertical)
    if horizontal_error > .18 or vertical_error > .50 or left.center[0] >= right_eye.center[0]:
        return None
    fraction = round((left.horizontal + right_eye.horizontal) / 2, 3)
    result = {"horizontal": iris_direction(fraction), "irisFraction": fraction}
    if not pose or abs(pose["yawDeg"]) > 58 or abs(pose["pitchDeg"]) > 48:
        return result

    height, width = image_shape[:2]
    origin = [(x + (left.center[0] + right_eye.center[0]) / 2) / width,
              (y + (left.center[1] + right_eye.center[1]) / 2) / height]
    if not all(0 <= coord <= 1 for coord in origin):
        return result
    ux = (left.axis[0] + right_eye.axis[0]) / 2
    uy = (left.axis[1] + right_eye.axis[1]) / 2
    # Use bounded angular offsets only as a screen-relative approximation.
    sideways = 52 * (fraction - .5)
    down = 20 * (left.vertical + right_eye.vertical) / 2
    yaw = pose["yawDeg"] + sideways * ux - down * uy
    pitch = pose["pitchDeg"] - sideways * uy - down * ux
    size_support = min(1, left.span / 20, right_eye.span / 20,
                       left.openness / .23, right_eye.openness / .23)
    confidence = .56 + .32 * size_support - .8 * horizontal_error - .17 * vertical_error
    result.update(gaze_angles(yaw, pitch), origin=[round(value, 5) for value in origin],
                  confidence=round(max(0, confidence), 3), basis="head-and-irises")
    return result


def continuous(timeline, shots, track, before, after):
    """Check each intervening source-clock cell for exactly the same visible track."""
    face_id, track_id = track
    gap = after - before
    if gap <= 0 or gap > MAX_SAMPLE_GAP_MS or bisect_right(shots, before) != bisect_right(shots, after):
        return False
    frames, step = timeline["frames"], timeline["stepMs"]
    for index in range(before // step, after // step + 1):
        if index >= len(frames):
            return False
        matches = [hit for hit in frames[index] if hit[0] == track_id]
        if len(matches) != 1 or matches[0][6] != face_id:
            return False
    return True


def shot_starts(timeline):
    """Return sorted valid shot boundaries shared by the worker and temporal filter."""
    return sorted(value for value in timeline.get("shotStartsMs") or () if type(value) is int and value >= 0)


def smoothed_angles(before, current, after, previous_weight):
    """Attenuate small jitter and isolated weak gaze outliers, preserving rapid turns."""
    fields = ("yawDeg", "pitchDeg")
    if not all(field in row for row in (before, current, after) for field in fields):
        return None
    a, b, c = [(row["yawDeg"], row["pitchDeg"]) for row in (before, current, after)]
    error_before = hypot(a[0] - b[0], a[1] - b[1])
    error_after = hypot(c[0] - b[0], c[1] - b[1])
    predicted = tuple(previous * previous_weight + following * (1 - previous_weight)
                      for previous, following in zip(a, c))
    if max(error_before, error_after) <= 11:
        return ((predicted[0] + b[0]) / 2, (predicted[1] + b[1]) / 2)
    if (current.get("confidence", 1) < .68 <= min(before.get("confidence", 0), after.get("confidence", 0))
            and min(error_before, error_after) >= 14
            and hypot(a[0] - c[0], a[1] - c[1]) <= 7):
        return predicted
    return None


def stabilize_field(rows, index, field, render):
    """Update a measured middle sample while preserving its immutable raw witness."""
    neighbors = [row.get(field) or {} for _, row in rows[index - 1:index + 2]]
    before, current, after = neighbors
    updated = dict(current)
    left_time, stamp, right_time = (time for time, _ in rows[index - 1:index + 2])
    previous_weight = (right_time - stamp) / (right_time - left_time)
    if values := smoothed_angles(before, current, after, previous_weight):
        result = render(*values)
        if any(result[key] != current[key] for key in ("yawDeg", "pitchDeg")):
            updated.update(result, rawYawDeg=current["yawDeg"], rawPitchDeg=current["pitchDeg"])
    if field == "gaze" and all("irisFraction" in row for row in neighbors):
        left, fraction, right = (row["irisFraction"] for row in neighbors)
        if max(abs(left - fraction), abs(right - fraction)) <= .13:
            filtered = round((left * previous_weight + fraction + right * (1 - previous_weight)) / 2, 3)
            if filtered != fraction:
                updated.update(irisFraction=filtered, horizontal=iris_direction(filtered),
                               rawIrisFraction=fraction)
    return updated


def stabilize_tracks(observations, timeline):
    """Smooth only supported samples inside one visible track and one shot."""
    shots = shot_starts(timeline)
    for track, rows in observations.items():
        raw = [(stamp, dict(person)) for stamp, person in rows]
        for index in range(1, len(rows) - 1):
            stamp, person = rows[index]
            if (not continuous(timeline, shots, track, rows[index - 1][0], stamp)
                    or not continuous(timeline, shots, track, stamp, rows[index + 1][0])):
                continue
            for field, render in (("headPose", pose_angles), ("gaze", gaze_angles)):
                if field in person:
                    person[field] = stabilize_field(raw, index, field, render)
