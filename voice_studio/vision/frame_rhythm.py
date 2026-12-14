"""Find visually matching motifs that also form a measured row."""

from concurrent.futures import ThreadPoolExecutor
import os

import cv2
import numpy as np

MAX_RHYTHM_SIZE = 448
MAX_SEEDS = 18
MAX_MATCHES = 18
MAX_RHYTHMS = 4
MATCH_THRESHOLD = .72
STEP_TOLERANCE = .15
MIN_AXIS_GRADIENT_RATIO = .35
MIN_THREE_MATCH_QUALITY = .87


def seed_points(channel, side):
    """Propose textured patches across the raster without a user-selected region."""
    radius = side // 2
    height, width = channel.shape
    texture = cv2.cornerMinEigenVal(channel, 7)
    # A spatial grid prevents clutter in one corner from taking every proposal.
    cell_rows, cell_columns = 5, 8
    proposals = []
    for row in range(cell_rows):
        top = max(radius, row * height // cell_rows)
        bottom = min(height - radius, (row + 1) * height // cell_rows)
        if bottom <= top:
            continue
        for column in range(cell_columns):
            left = max(radius, column * width // cell_columns)
            right = min(width - radius, (column + 1) * width // cell_columns)
            if right <= left:
                continue
            _, score, _, (x, y) = cv2.minMaxLoc(texture[top:bottom, left:right])
            if score > 2e-5:
                proposals.append((score, x + left, y + top))
    proposals.sort(reverse=True)
    return [(x, y) for _, x, y in proposals[:MAX_SEEDS]]


class _MatchBuffers:
    """Hold per-channel scratch space. Parallel frames never share writable arrays."""

    def __init__(self, channel):
        """Allocate a flat score array so every scale gets contiguous rows."""
        self.scores = np.empty(channel.size, dtype=np.float32)
        self.patterns = {}

    def compare(self, channel, template, size):
        """Overwrite both destinations before the caller suppresses peaks in place."""
        if size not in self.patterns:
            self.patterns[size] = np.empty((size, size), dtype=template.dtype)
        pattern = cv2.resize(template, (size, size), dst=self.patterns[size],
                             interpolation=cv2.INTER_LINEAR)
        rows, cols = channel.shape[0] - size + 1, channel.shape[1] - size + 1
        if rows <= 0 or cols <= 0:
            # OpenCV can reverse the inputs when a tiny frame fits inside the pattern.
            return cv2.matchTemplate(channel, pattern, cv2.TM_CCOEFF_NORMED)
        dest = self.scores[:rows * cols].reshape(rows, cols)
        return cv2.matchTemplate(channel, pattern, cv2.TM_CCOEFF_NORMED, result=dest)


def local_matches(channel, template, side, buffers=None):
    """Compare a motif at nearby scales and deduplicate physical occurrences."""
    matches = []
    gap = round(side * .7)
    if buffers is None:
        buffers = _MatchBuffers(channel)
    for scale in (.83, 1., 1.17):
        size = max(7, round(side * scale))
        scores = buffers.compare(channel, template, size)
        for _ in range(MAX_MATCHES):
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score < MATCH_THRESHOLD:
                break
            matches.append((float(score), x + size / 2., y + size / 2., size))
            scores[max(0, y - gap):y + gap + 1, max(0, x - gap):x + gap + 1] = -1.
    selected = []
    for score, x, y, size in sorted(matches, reverse=True):
        if all((x - old_x)**2 + (y - old_y)**2 >= (.72 * side)**2 for _, old_x, old_y, _ in selected):
            selected.append((score, x, y, size))
            if len(selected) == MAX_MATCHES:
                break
    return selected


def best_spacing(projected, qualities, min_step):
    """Find a consistent lattice step, allowing gaps without making up hidden motifs."""
    order = np.argsort(projected)
    projected = projected[order]
    qualities = qualities[order]
    gaps = np.diff(projected)
    steps = {round(float(gap / multiple), 1) for gap in gaps for multiple in (1, 2, 3)
             if gap / multiple >= min_step}
    best = None
    for step in sorted(steps):
        cell = np.rint(projected / step).astype(int)
        error = np.abs(projected / step - cell)
        valid = np.flatnonzero(error <= STEP_TOLERANCE)
        if len(valid) < 3 or len(set(cell[valid])) != len(valid):
            continue
        # An interior gap can be an occlusion; an isolated endpoint can be another region.
        while len(valid) >= 4 and cell[valid[1]] - cell[valid[0]] > 1:
            valid = valid[1:]
        while len(valid) >= 4 and cell[valid[-1]] - cell[valid[-2]] > 1:
            valid = valid[:-1]
        observed_gaps = np.diff(cell[valid])
        fill = len(valid) / (cell[valid[-1]] - cell[valid[0]] + 1)
        if observed_gaps.max() > 2 or fill < .70 or not np.any(observed_gaps == 1):
            continue
        # With only three observations, every occurrence must match well and be consecutive.
        median_quality = float(np.median(qualities[valid]))
        if len(valid) == 3 and (observed_gaps.max() > 1 or qualities[valid].min() < MIN_THREE_MATCH_QUALITY):
            continue
        if median_quality < .81:
            continue
        score = float(np.sum(qualities[valid] - .58) - .16 * error[valid].sum() - .07 * np.sum(observed_gaps - 1))
        if best is None or score > best[0]:
            best = score, step, order[valid], float(np.max(error[valid])), median_quality
    return best


def normalized_gradient_covariance(template):
    """Measure how much the template varies in each direction, independent of contrast."""
    horizontal = cv2.Sobel(template, cv2.CV_32F, 1, 0)[1:-1, 1:-1]
    vertical = cv2.Sobel(template, cv2.CV_32F, 0, 1)[1:-1, 1:-1]
    gradients = np.column_stack((horizontal.ravel(), vertical.ravel()))
    covariance = gradients.T @ gradients
    return covariance / max(float(np.trace(covariance)), 1.)


def repeated_row(matches, seed, side, gradient_covariance):
    """Confirm at least three separate visual matches with shared direction and spacing."""
    observed = np.asarray(matches)
    qualities, points = observed[:, 0], observed[:, 1:3]
    offset = points - seed
    distance = np.linalg.norm(offset, axis=1)
    best = None
    for index in np.flatnonzero(distance > side):
        axis = offset[index] / distance[index]
        # Matching patches can slide along a continuous contour without finding a repeated element.
        if axis @ gradient_covariance @ axis < MIN_AXIS_GRADIENT_RATIO:
            continue
        if axis[0] < 0 or (axis[0] == 0 and axis[1] < 0):
            axis = -axis
        on_line = np.flatnonzero(np.abs(offset @ [-axis[1], axis[0]]) <= .20 * side)
        if len(on_line) < 3:
            continue
        fit = best_spacing(offset[on_line] @ axis, qualities[on_line], .95 * side)
        if fit is None:
            continue
        score, step, indices, deviation, quality = fit
        indices = on_line[indices]
        if best is None or score > best["score"]:
            confidence = min(.99, np.median(qualities[indices]) * (.79 + .042 * min(5, len(indices))))
            best = {"score": score, "points": points[indices], "step": step, "axis": axis,
                    "confidence": confidence, "sizes": observed[indices, 3], "matchScore": quality,
                    "spacingDeviation": deviation}
    return best


def channel_groups(channel, side):
    """Search proposals in one luminance or red–green contrast channel."""
    radius = side // 2
    groups = []
    buffers = None
    # All patches have the same shape and dtype. Keep at most MAX_SEEDS exact
    # byte keys for this channel only, including negative results.
    searches = {}
    for x, y in seed_points(channel, side):
        template = channel[y-radius:y+radius+1, x-radius:x+radius+1]
        key = template.tobytes()
        if key not in searches:
            searches[key] = None
            if np.std(template) < 2.5:
                continue
            if buffers is None:
                buffers = _MatchBuffers(channel)
            matches = local_matches(channel, template, side, buffers)
            if len(matches) >= 3:
                searches[key] = (matches, normalized_gradient_covariance(template))
        if searches[key] is None:
            continue
        # Each seed has its own lattice origin even for pixel-identical motifs.
        matches, covariance = searches[key]
        group = repeated_row(matches, np.array([x + .5, y + .5]), side, covariance)
        if group is not None:
            groups.append(group)
    return groups


def duplicate_row(candidate, chosen):
    """Suppress a second template for the same visible row."""
    if abs(candidate["axis"] @ chosen["axis"]) < .97:
        return False
    distance = np.linalg.norm(candidate["points"][:, None] - chosen["points"][None, :], axis=2)
    near_count = np.count_nonzero((distance < .56 * min(candidate["step"], chosen["step"])).any(axis=1))
    return near_count >= max(2, .58 * min(len(candidate["points"]), len(chosen["points"])))


def consistent_appearance(lab, group):
    """Reject otherwise similar contours when their visible patches have different tones."""
    medians = []
    for (x, y), size in zip(group["points"], group["sizes"]):
        radius = max(2, round(size * .4))
        center_x, center_y = round(x), round(y)
        patch = lab[max(0, center_y - radius):center_y + radius + 1,
                    max(0, center_x - radius):center_x + radius + 1]
        medians.append(np.median(patch.reshape(-1, 3), axis=0))
    span = np.ptp(medians, axis=0)
    return span[0] <= 45 and np.linalg.norm(span[1:]) <= 26


# Workers start on first submission. The outer geometry stage uses at most three frame workers.
_COLOR_POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="geometry-color")


def parallel_color():
    """Only overlap color and luminance on hosts with room for both worker groups."""
    if os.getenv("AG_MEDIA_PILOT") != "1" or os.getenv("AG_MEDIA_PARALLEL_RHYTHM", "1") != "1":
        return False
    if os.getenv("VOICE_GEOMETRY_WORKERS") == "1":
        return False
    from voice_studio.core.media_resources import host_memory_mib, host_threads, resource_override
    threads = resource_override("VOICE_CPU_BUDGET", host_threads())
    return threads >= 8 and resource_override("VOICE_MEMORY_MIB", host_memory_mib()) >= 8192


def channel_candidates(lab, side):
    """Reuse a contiguous channel across all template searches. Keep the original ranking order."""
    luminance = cv2.extractChannel(lab, 0)
    color = cv2.extractChannel(lab, 1)
    if np.ptp(color) < 10:
        return channel_groups(luminance, side) if np.ptp(luminance) >= 10 else []
    if np.ptp(luminance) < 10:
        return channel_groups(color, side)
    if parallel_color():
        future = _COLOR_POOL.submit(channel_groups, color, side)
        return channel_groups(luminance, side) + future.result()
    return channel_groups(luminance, side) + channel_groups(color, side)


def find_rhythms(frame):
    """Return measured motif centers and their apparent image-space period."""
    height, width = frame.shape[:2]
    scale = min(1., MAX_RHYTHM_SIZE / max(height, width))
    work = frame
    if scale < 1.:
        work_size = round(width * scale), round(height * scale)
        work = cv2.resize(frame, work_size, interpolation=cv2.INTER_AREA)
    # A patch spans the detail around each motif; phase estimates use only observed centers.
    side = max(13, int(round(min(work.shape[:2]) * .075)) | 1)
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    candidates = channel_candidates(lab, side)
    selected = []
    for candidate in sorted(candidates, key=lambda item: -item["score"]):
        diagonal = .30 < abs(candidate["axis"][0]) < .95
        if diagonal and candidate["matchScore"] < .87:
            continue
        if consistent_appearance(lab, candidate) and not any(duplicate_row(candidate, chosen) for chosen in selected):
            selected.append(candidate)
            if len(selected) == MAX_RHYTHMS:
                break
    pixel_scale = np.array([width / work.shape[1], height / work.shape[0]])
    for item in selected:
        item["points"] *= pixel_scale
        item["sizes"] = item["sizes"][:, None] * pixel_scale
        scaled_axis = item["axis"] * pixel_scale
        stretch = np.linalg.norm(scaled_axis)
        item["axis"] = scaled_axis / stretch
        item["step"] *= stretch
    return selected
