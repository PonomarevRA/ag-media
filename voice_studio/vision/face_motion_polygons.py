"""Build normalized face masks from measured contours in oriented source pixels."""

from math import cos, dist, pi, sin


def area(ring):
    """Return signed pixel area, positive for clockwise rings on the image."""
    total = 0
    for i, (x, y) in enumerate(ring):
        a, b = ring[i - 1]
        total += a * y - b * x
    return total / 2


def contains(ring, point):
    """Test whether a pixel point lies inside a possibly concave contour."""
    x, y = point
    inside = False
    for i, (a, b) in enumerate(ring):
        c, d = ring[i - 1]
        if (b > y) != (d > y) and x < a + (y - b) * (c - a) / (d - b):
            inside = not inside
    return inside


def clip(subject, boundary):
    """Intersect a contour with a convex clockwise boundary, retaining edge crossings."""
    # Sutherland–Hodgman clipping works for both the frame and the fitted iris.
    for i, (x, y) in enumerate(boundary):
        if not subject:
            break
        start_x, start_y = boundary[i - 1]
        dx, dy = x - start_x, y - start_y
        previous = subject[-1]
        before = dx * (previous[1] - y) - dy * (previous[0] - x)
        output = []
        for point in subject:
            after = dx * (point[1] - y) - dy * (point[0] - x)
            if (before >= 0) != (after >= 0):
                t = before / (before - after)
                px, py = previous
                output.append((px + t * (point[0] - px), py + t * (point[1] - py)))
            if after >= 0:
                output.append(point)
            previous, before = point, after
        subject = output
    return subject


def visible_iris(eye, center, rim, span):
    """Fit the opposite MediaPipe rim pairs and return only the part between the lids.

    eye and rim are pixel contours, center is the measured iris point and span is
    the distance between canthi. Reject a hidden center or unsupported rim.
    """
    if not contains(eye, center) or not contains(rim, center):
        return []
    axes = []
    for first, last in zip(rim[:2], rim[2:]):
        diameter = dist(first, last)
        if not max(2, span * .12) <= diameter <= span * .7:
            return []
        midpoint = ((first[0] + last[0]) / 2, (first[1] + last[1]) / 2)
        if dist(midpoint, center) > diameter * .2:
            return []
        axes.append(((first[0] - last[0]) / 2, (first[1] - last[1]) / 2))
    (ux, uy), (vx, vy) = axes
    cx, cy = center
    ellipse = []
    for step in range(20):
        angle = step * pi / 10
        ellipse.append((cx + ux * cos(angle) + vx * sin(angle),
                        cy + uy * cos(angle) + vy * sin(angle)))
    if area(ellipse) < 0:
        ellipse.reverse()
    visible = clip(eye, ellipse)
    if abs(area(visible)) < max(2, .25 * area(ellipse)):
        return []
    return visible


def normalized(ring, width, height):
    """Serialize a visible pixel contour at subpixel precision in a width × height frame."""
    return [[round(min(1, max(0, x / width)), 6), round(min(1, max(0, y / height)), 6)]
            for x, y in ring]
