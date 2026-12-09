"""Register static environment surfaces across cuts using local visual anchors."""

import cv2
import numpy as np

def grow_mask(mask, radius):
    """Expand a binary mask by a distance in output pixels."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def surface_mask(points, shape):
    """Rasterize a normalized polygon at the actual output size."""
    height, width = shape
    polygon = np.rint(np.array(points) * (width - 1, height - 1)).astype(np.int32)
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [polygon], 1)
    return mask.astype(bool)


def surface_features(detector, image, polygon, closed):
    """Describe only nearby visible anchors belonging to the static surface."""
    visible = grow_mask(polygon, 24) & ~grow_mask(closed, 3)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return detector.detectAndCompute(gray, visible.astype(np.uint8))


def fit_surface(reference, foreground, target, image, excluded, source):
    """Accept a planar transfer only when features and visible pixel neighborhoods agree."""
    if min(target.sum(), source.sum()) < 120:
        return None, {"status": "surface-too-small"}
    detector = cv2.SIFT_create(nfeatures=1400, contrastThreshold=.018)
    old, old_descriptors = surface_features(detector, image, source, excluded)
    new, new_descriptors = surface_features(detector, reference, target, foreground)
    if old_descriptors is None or new_descriptors is None or len(new_descriptors) < 2:
        return None, {"status": "no-anchors"}
    pairs = cv2.BFMatcher().knnMatch(old_descriptors, new_descriptors, k=2)
    matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .72 * pair[1].distance]
    # Repeated stone patterns can produce multiple matches to one target feature.
    unique = {}
    for match in sorted(matches, key=lambda item: item.distance):
        unique.setdefault(match.trainIdx, match)
    if len(unique) < 12:
        return None, {"status": "insufficient-matches", "matches": len(unique)}
    src = np.float32([old[item.queryIdx].pt for item in unique.values()])
    dst = np.float32([new[item.trainIdx].pt for item in unique.values()])
    transform, support = cv2.findHomography(src, dst, cv2.RANSAC, 3)
    if transform is None or not np.isfinite(transform).all():
        return None, {"status": "different-perspective"}
    inliers = support.ravel().astype(bool)
    count = int(inliers.sum())
    evidence = {"matches": len(unique), "inliers": count}
    if count < max(12, .52 * len(unique)):
        return None, {"status": "different-perspective", **evidence}
    hull = cv2.convexHull(dst[inliers])
    if cv2.contourArea(hull) < max(120, .025 * target.sum()):
        return None, {"status": "anchors-too-local", **evidence}

    height, width = target.shape
    aligned = cv2.warpPerspective(image, transform, (width, height))
    visible = source & ~grow_mask(excluded, 3)
    visible = cv2.warpPerspective(visible.astype(np.uint8), transform, (width, height),
                                  flags=cv2.INTER_NEAREST)
    visible = cv2.erode(visible, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT,
                        borderValue=0).astype(bool)
    observed = visible & target & ~foreground
    if observed.sum() < max(120, .06 * target.sum()):
        return None, {"status": "insufficient-visible-overlap", **evidence}
    difference = reference[observed].astype(np.float32) - aligned[observed]
    color_shift = np.median(difference, axis=0).clip(-20, 20)
    error = float(np.percentile(np.abs(difference - color_shift).mean(axis=1), 75))
    evidence["visibleErrorP75"] = round(error, 2)
    if error > 24:
        return None, {"status": "photometric-mismatch", **evidence}
    anchors = np.zeros(target.shape, np.uint8)
    cv2.fillConvexPoly(anchors, np.rint(hull).astype(np.int32), 1)
    distance = cv2.distanceTransform(1 - anchors, cv2.DIST_L2, 3)
    projection = visible & target & (distance < min(110, width * .12))
    colors = np.rint(aligned.astype(np.float32) + color_shift).clip(0, 255).astype(np.uint8)
    return (colors, projection), {"status": "matched", **evidence}


def transfer_surfaces(plate, reference, hole, reliable, donor_map, candidates):
    """Use clean local-plane evidence before the more general temporal match where both exist."""
    ordered = []
    for index, image, excluded, spec, clock in candidates:
        target = surface_mask(spec["target_polygon"], hole.shape)
        source = surface_mask(spec["source_polygon"], hole.shape)
        fit, details = fit_surface(reference, hole, target, image, excluded, source)
        evidence = {"surfaceId": spec["surface_id"], "label": spec["label"], "donorIndex": index,
                    "sourceFrame": clock, "targetPolygon": spec["target_polygon"],
                    "sourcePolygon": spec["source_polygon"], **details, "transferredPixels": 0}
        ordered.append((fit, evidence))
    # Keep overlapping fits deterministic and give the lower measured error first use.
    ordered.sort(key=lambda row: row[1].get("visibleErrorP75", float("inf")))
    claimed = np.zeros_like(hole)
    for fit, evidence in ordered:
        if fit is None:
            continue
        image, visible = fit
        use = hole & ~claimed & visible
        # Overwrite a temporal match only if the same-plane donor agrees tightly on the visible surround.
        if evidence["visibleErrorP75"] > 16:
            use &= ~reliable
        evidence["replacedTemporalPixels"] = int((use & reliable).sum())
        plate[use] = image[use]
        reliable[use] = True
        claimed[use] = True
        donor_map[use] = evidence["donorIndex"]
        evidence["transferredPixels"] = int(use.sum())
    return [evidence for _, evidence in ordered]
