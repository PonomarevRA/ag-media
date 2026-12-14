"""Locate repeated screen-like controls without inferring clickability or reading text."""
from math import hypot

MAX_SIDE = 720
MAX_CANDIDATES = 40
MAX_OUTPUT = 16


def overlap(a, b):
    """Measure intersection over union of axis-aligned x, y, width, height boxes."""
    x, y, w, h = a
    u, v, p, q = b
    width = max(0, min(x+w, u+p) - max(x, u))
    height = max(0, min(y+h, v+q) - max(y, v))
    area = width * height
    return area / (w*h + p*q - area)


def outlines(image):
    """Extract closed near-orthogonal contours at a fixed maximum cost per frame."""
    import cv2
    height, width = image.shape[:2]
    if min(height, width) < 64:
        return []
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if max(height, width) > MAX_SIDE:
        scale = MAX_SIDE / max(height, width)
        width, height = round(width*scale), round(height*scale)
        if min(width, height) < 16:
            return []
        gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_LINEAR)
    gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, None)
    _, binary = cv2.threshold(gradient, 14, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    possible = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (9 <= h <= .16*height and 13 <= w <= .64*width and .84 <= w/h <= 16):
            continue
        if x == 0 or y == 0 or x+w == width or y+h == height:
            continue
        # A long open stroke traces its own narrow boundary and has little filled area.
        coverage = cv2.contourArea(contour) / ((w-1)*(h-1))
        if coverage < .82:
            continue
        vertices = cv2.approxPolyDP(contour, max(1.5, .15*min(w, h)), True)
        if len(vertices) != 4 or not cv2.isContourConvex(vertices):
            continue
        sides = vertices.reshape(4, 2).tolist()
        if not orthogonal(sides):
            continue
        # The core should contain a small glyph, label or icon, not just a flat pane.
        core = gradient[y+3:y+h-3, x+3:x+w-3]
        ink = cv2.countNonZero(cv2.threshold(core, 34, 255, cv2.THRESH_BINARY)[1]) / core.size
        box = [round(x/width, 5), round(y/height, 5), round(w/width, 5), round(h/height, 5)]
        possible.append(dict(box=box, coverage=coverage, ink=ink))
    chosen = []
    for item in sorted(possible, key=lambda x: -x["box"][2]*x["box"][3]):
        if all(overlap(item["box"], prior["box"]) < .55 for prior in chosen):
            chosen.append(item)
        if len(chosen) == MAX_CANDIDATES:
            break
    return chosen


def orthogonal(points):
    """Require four nearly axis-aligned sides with near-right angles at each junction."""
    vectors = []
    for (x, y), (u, v) in zip(points, points[1:] + points[:1]):
        dx, dy = u-x, v-y
        length = hypot(dx, dy)
        if not length or min(abs(dx), abs(dy)) > .24*length:
            return False
        vectors.append((dx/length, dy/length))
    for (x, y), (u, v) in zip(vectors, vectors[1:] + vectors[:1]):
        if abs(x*u + y*v) > .27:
            return False
    return True


def aligned(a, b):
    """Require row or column alignment and similar heights across separated boxes."""
    x, y, w, h = a
    u, v, p, q = b
    if abs(h-q) > .27*max(h, q):
        return False
    if x+w <= u or u+p <= x:
        return abs(y+h/2-v-q/2) < .20*max(h, q)
    if y+h <= v or v+q <= y:
        return abs(w-p) < .20*max(w, p) and abs(x-u) < .09*max(w, p)
    return False


def candidates(image, facts):
    """Keep marked, aligned rectangles and reuse the frame's junctions as supporting evidence."""
    items = [item for item in outlines(image) if .015 <= item["ink"] <= .78]
    corners = facts.get("corners", ())
    result = []
    for item in items:
        box = item["box"]
        count = sum(aligned(box, other["box"]) for other in items)
        if not count:
            continue
        x, y, w, h = box
        supported = any(min(abs(c["x"]-x), abs(c["x"]-x-w)) < .012 and
                        min(abs(c["y"]-y), abs(c["y"]-y-h)) < .012 for c in corners)
        score = .47 + .18*item["coverage"] + .055*min(count, 4) + .05*supported
        result.append(dict(box=box, support=count, confidence=round(score, 3)))
    return sorted(result, key=lambda item: -item["confidence"])


def stable(previous, current, previous_ms):
    """Corroborate only an ordered pair from a single shot, supplied by the caller."""
    remaining = list(previous)
    confirmed = []
    for item in current:
        if not remaining:
            break
        matches = [overlap(item["box"], earlier["box"]) for earlier in remaining]
        best = max(matches)
        if best < .76:
            continue
        prior = remaining.pop(matches.index(best))
        confirmed.append(dict(kind="control-shape", box=item["box"], basis="closed-aligned-pair",
                              support=min(item["support"], prior["support"]),
                              confidence=min(item["confidence"], prior["confidence"]),
                              previousMs=previous_ms))
        if len(confirmed) == MAX_OUTPUT:
            break
    return confirmed
