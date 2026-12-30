"""Local one- or two-frame excursions with measured return to the background."""


def detect(before, middle, after, duration_ms):
    """Return ranked evidence, never an object label or a calibrated probability.

    The target must differ from both neighbours in the same colour channel.
    Subtracting the endpoint difference suppresses smooth motion and fades.
    Inputs are equally sized BGR uint8 preview frames in presentation order.
    """
    import cv2
    import numpy as np

    if not 0 < duration_ms <= 85 or before.shape != middle.shape or middle.shape != after.shape:
        return []
    h, w = middle.shape[:2]
    if h < 8 or w < 8:
        return []
    onset = cv2.absdiff(middle, before)
    offset = cv2.absdiff(middle, after)
    background = cv2.absdiff(before, after)
    strength = cv2.subtract(cv2.min(onset, offset), background)
    blue, green, red = cv2.split(strength)
    peak = cv2.max(blue, cv2.max(green, red))
    mask = cv2.compare(peak, 38, cv2.CMP_GE)
    count = cv2.countNonZero(mask)
    if count < 12 or count > h * w * .25:
        return []
    # An abrupt edit at either boundary is a poor witness for a local overlay.
    for change in (onset, offset):
        quiet = cv2.inRange(change, (0, 0, 0), (38, 38, 38))
        if cv2.countNonZero(quiet) < h * w * .60:
            return []
    joined = cv2.dilate(mask, np.ones((5, 9), np.uint8))
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        roi = np.s_[y:y+height, x:x+width]
        pixels = cv2.countNonZero(mask[roi])
        area = width * height
        if pixels < max(12, .055 * area) or area > .40 * w * h:
            continue
        # A moving bar also leaves its previous location empty. Demand a return
        # of the neighbourhood, not just of the few selected high-contrast pixels.
        margin = max(8, min(width, height))
        surrounding = background[max(0, y-margin):y+height+margin, max(0, x-margin):x+width+margin]
        quiet = cv2.inRange(surrounding, (0, 0, 0), (32, 32, 32))
        if quiet.size - cv2.countNonZero(quiet) > max(6, .20 * pixels):
            continue
        amplitude = cv2.mean(peak[roi], mask=mask[roi])[0]
        returned = max(cv2.mean(background[roi], mask=mask[roi])[:3])
        if amplitude < 52 or returned > min(26, .22 * amplitude):
            continue
        # The score ranks contrast and support, discounting imperfect returns.
        score = min(1., amplitude / 175) * min(1., (pixels / 96) ** .5)
        score *= 1. - returned / amplitude
        if score < .38:
            continue
        candidates.append(dict(box=[x/w, y/h, width/w, height/h],
                               score=round(score, 5), changedPixels=pixels))
    return sorted(candidates, key=lambda item: (item["score"], item["changedPixels"]),
                  reverse=True)[:4]


def local_transitions(before, current):
    """Find compact high-contrast edits on a quiet background, without requiring a return.

    Typing changes the cursor and neighboring glyphs together. A tight mask keeps
    the witness local even when the OCR crop needs context from the whole line.
    """
    import cv2
    import numpy as np

    height, width = current.shape[:2]
    diff = cv2.absdiff(before, current)
    quiet = cv2.inRange(diff, (0, 0, 0), (54, 54, 54))
    count = quiet.size - cv2.countNonZero(quiet)
    if not 8 <= count <= .015 * quiet.size:
        return []
    mask = cv2.bitwise_not(quiet)
    joined = cv2.dilate(mask, np.ones((3, 7), np.uint8))
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        dx, dy, w, h = cv2.boundingRect(mask[y:y+h, x:x+w])
        x, y = x + dx, y + dy
        if not (4 <= h <= .20 * height and 2 <= w <= .32 * width):
            continue
        roi = np.s_[y:y+h, x:x+w]
        pixels = cv2.countNonZero(mask[roi])
        if not max(8, .12*w*h) <= pixels <= .89*w*h:
            continue
        margin = max(8, h)
        near = mask[max(0, y-margin):y+h+margin, max(0, x-margin):x+w+margin]
        if cv2.countNonZero(near) - pixels > .25 * pixels:
            continue
        amplitude = max(cv2.mean(diff[roi], mask=mask[roi])[:3])
        if amplitude < 84:
            continue
        # Favor isolated changes over high-contrast fragments of a moving scene.
        score = min(1., amplitude / 145) * min(1., pixels / 30) * (.5 + .5 * pixels / count)
        candidates.append(dict(box=[x/width, y/height, w/width, h/height],
                               changedPixels=pixels, changeScore=round(score, 5)))
    return sorted(candidates, key=lambda item: item["changeScore"], reverse=True)[:2]
