"""Order existing scene detections when their exclusive regions have distinct depths."""

from itertools import combinations

import numpy as np

from voice_studio.vision.frame_pool import read_frame
from voice_studio.vision.depth_anything import DepthPass
from voice_studio.vision.scene_sampling import evenly_spaced


MAX_DEPTH_FRAMES = 6
MAX_OBJECTS = 8
MAX_REGIONS = 12


def candidates(frame, faces):
    """Map normalized source boxes to pairs with partial overlap and separate evidence."""
    objects = frame["objects"][:MAX_OBJECTS]
    regions = [("object", index, hit["label"], hit["box"]) for index, hit in enumerate(objects)]
    regions.extend(("face", index, None, box) for index, box in enumerate(faces[:MAX_REGIONS - len(objects)]))
    pairs = []
    for first, second in combinations(regions, 2):
        x, y, w, h = first[3]
        a, b, c, d = second[3]
        minimum_area = min(w * h, c * d)
        if minimum_area < .0006:
            continue
        width = max(0, min(x + w, a + c) - max(x, a))
        height = max(0, min(y + h, b + d) - max(y, b))
        if .08 <= width * height / minimum_area <= .82:
            pairs.append((first, second))
    return pairs


def sample_region(depth, box, exclude):
    """Read the central part of a box without shared pixels or uncertain outer edges."""
    height, width = depth.shape
    x, y, w, h = box
    x0, x1 = max(0, round((x + .12 * w) * width)), min(width, round((x + .88 * w) * width))
    y0, y1 = max(0, round((y + .12 * h) * height)), min(height, round((y + .88 * h) * height))
    if x1 <= x0 or y1 <= y0:
        return None
    a, b, c, d = exclude
    columns = np.arange(x0, x1) / width
    rows = np.arange(y0, y1) / height
    overlap = ((rows >= b) & (rows < b + d))[:, None] & ((columns >= a) & (columns < a + c))
    visible = depth[y0:y1, x0:x1][~overlap]
    if visible.size < 32 or visible.size < overlap.size * .2:
        return None
    return np.percentile(visible, [25, 50, 75])


def order_pair(depth, first, second):
    """Return an ordering only if both depth distributions are clearly separated."""
    a = sample_region(depth, first[3], second[3])
    b = sample_region(depth, second[3], first[3])
    if a is None or b is None:
        return None
    if b[1] > a[1]:
        first, second, a, b = second, first, b, a
    if a[1] - b[1] < .12 or a[0] - b[2] < .02:
        return None

    def item(region, median):
        kind, index, label, box = region
        return {"kind": kind, "index": index, "label": label,
                "box": dict(zip(("x", "y", "width", "height"), box)), "depth": round(float(median), 3)}

    return {"front": item(first, a[1]), "behind": item(second, b[1]), "separation": round(float(a[1] - b[1]), 3)}


def annotate_depth(frames, samples, folder, cv2, *, pilot=None):
    """Spend inference only on frames where 2D detection has an occlusion ambiguity."""
    pilot = DepthPass() if pilot is None else pilot
    if not pilot.available:
        return pilot.report()
    rows = {frame["sourceFrame"]: frame for frame in frames}
    shortlist = []
    for index, sample in enumerate(samples):
        if sample.get("supplementalOnly"):
            continue
        frame = rows.get(sample["sourceFrame"])
        if frame is not None and (pairs := candidates(frame, sample.get("faces", ()))):
            shortlist.append((index, frame, pairs))
    count = 0
    for index, frame, pairs in evenly_spaced(shortlist, MAX_DEPTH_FRAMES):
        if not pilot.available:
            break
        image = read_frame(folder / f"{index:04}.jpg", cv2)
        if image is None or (depth := pilot.estimate(image)) is None:
            continue
        frame["depthMeasured"] = True
        ordered = [ordered for a, b in pairs if (ordered := order_pair(depth, a, b))]
        if ordered:
            frame["depthPairs"] = ordered[:8]
            count += len(frame["depthPairs"])
    return {**pilot.report(), "candidateFrames": len(shortlist), "pairs": count}
