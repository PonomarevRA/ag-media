"""Recover a single video background plate with explicit pixel provenance."""

import cv2
import numpy as np

from voice_studio.vision.background_surfaces import grow_mask, transfer_surfaces


def align_donor(reference, image, mask, reference_mask, rim):
    """Fit camera motion on visible features and qualify it on the visible mask rim."""
    height, width = reference.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    points = cv2.goodFeaturesToTrack(gray, 500, .008, 7, mask=(~mask).astype(np.uint8))
    transform = np.eye(2, 3, dtype=np.float32)
    if points is not None and len(points) >= 12:
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(gray, ref_gray, points, None)
        if tracked is not None:
            x = np.rint(tracked[:, 0, 0]).astype(int).clip(0, width - 1)
            y = np.rint(tracked[:, 0, 1]).astype(int).clip(0, height - 1)
            good = (status.ravel() == 1) & ~reference_mask[y, x]
            if good.sum() >= 12:
                fit, inliers = cv2.estimateAffinePartial2D(points[good], tracked[good], ransacReprojThreshold=2)
                if fit is not None and inliers is not None and inliers.sum() >= max(12, good.sum() * .55):
                    scale = np.hypot(fit[0, 0], fit[1, 0])
                    if .87 <= scale <= 1.15 and np.linalg.norm(fit[:, 2]) < width * .18:
                        transform = fit

    aligned = cv2.warpAffine(image, transform, (width, height))
    valid = cv2.warpAffine((~mask).astype(np.uint8), transform, (width, height),
                           flags=cv2.INTER_NEAREST).astype(bool)
    # Erode warped visibility to discard pixels interpolated across a foreground edge.
    valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    check = np.flatnonzero(valid & rim)
    if check.size < max(24, np.count_nonzero(rim) * .15):
        return None
    check = check[::max(1, check.size // 4000)]
    delta = reference.reshape(-1, 3)[check].astype(np.float32) - aligned.reshape(-1, 3)[check]
    correction = np.median(delta, axis=0).clip(-14, 14)
    error = float(np.median(np.abs(delta - correction).mean(axis=1)))
    if error > 19:
        return None
    corrected = np.rint(aligned.astype(np.float32) + correction).clip(0, 255).astype(np.uint8)
    return corrected, valid, error


def observed_fill(reference, hole, aligned):
    """Copy a sharp donor pixel after a second independently sampled frame agrees."""
    plate = reference.copy()
    seed = np.zeros_like(reference)
    alternative = np.zeros_like(reference)
    votes = np.zeros(hole.shape, np.uint8)
    seen = np.zeros_like(votes)
    donor_index = np.zeros_like(votes)
    alternate_index = np.zeros_like(votes)
    for index, image, valid in aligned:
        eligible = valid & hole
        seen[eligible] += 1
        new = eligible & (votes == 0)
        seed[new] = image[new]
        agree = np.max(cv2.absdiff(seed, image), axis=2) <= 21
        confirmed = eligible & agree & (votes == 1)
        plate[confirmed] = seed[confirmed]
        donor_index[new] = index
        # A foreground fragment missed in the first frame must not veto two agreeing donors.
        conflict = eligible & ~agree & (votes == 1)
        agreed_alternate = conflict & (alternate_index > 0) & (np.max(cv2.absdiff(alternative, image), axis=2) <= 21)
        plate[agreed_alternate] = alternative[agreed_alternate]
        donor_index[agreed_alternate] = alternate_index[agreed_alternate]
        votes[agreed_alternate] = 2
        unmatched = conflict & (alternate_index == 0)
        alternative[unmatched] = image[unmatched]
        alternate_index[unmatched] = index
        votes[eligible & agree] += 1
    reliable = votes >= 2
    donor_index[~reliable] = 0
    return plate, reliable, seen, donor_index


def background_depth_guide(depth, hole):
    """Extend observed depth into the removal area using nearest exterior pixels."""
    if depth is None or depth.shape != hole.shape or not hole.any() or hole.all():
        return None
    _, labels = cv2.distanceTransformWithLabels(hole.astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    nearest = np.zeros(int(labels.max()) + 1, dtype=np.float32)
    nearest[labels[~hole]] = depth[~hole]
    return nearest[labels]


def spatial_fill(plate, missing, texture, depth_guide=None):
    """Fill hidden pixels, optionally borrowing high frequencies from clean nearby patches."""
    if not missing.any():
        return plate
    smooth = cv2.inpaint(plate, missing.astype(np.uint8), 5, cv2.INPAINT_NS)
    if not texture:
        return smooth

    # A same-height preference helps avoid sampling grass into the sky or a table into a wall.
    h, w = missing.shape
    radius, step = 9, 10
    patch = 2 * radius + 1
    valid_distance = cv2.distanceTransform((~missing).astype(np.uint8), cv2.DIST_L2, 3)
    rim_distance = cv2.distanceTransform(missing.astype(np.uint8), cv2.DIST_L2, 3)
    y, x = np.mgrid[radius:h-radius:step, radius:w-radius:step]
    good = valid_distance[y, x] >= radius * 1.45
    ys, xs = y[good], x[good]
    if not ys.size:
        return smooth
    # The smooth inpaint can continue vertical subject edges into the hole. Use visible
    # pixels on the same row to guide the color and carry horizontal scene structure.
    horizontal = horizontal_guide(plate, missing, smooth)
    guide = cv2.GaussianBlur(horizontal, (13, 5), 0)
    detail = plate.astype(np.float32) - cv2.GaussianBlur(plate.astype(np.float32), (9, 9), 0)
    colors = guide[ys, xs]
    weights = np.outer(np.hanning(patch), np.hanning(patch)).astype(np.float32)
    result = np.zeros_like(detail)
    total = np.zeros_like(missing, dtype=np.float32)
    for row, col in zip(y.ravel(), x.ravel()):
        target = np.s_[row-radius:row+radius+1, col-radius:col+radius+1]
        patch_mask = missing[target]
        if not patch_mask.any():
            continue
        distance = np.abs(ys - row)
        nearby = np.flatnonzero(distance <= max(12, h // 14))
        if not nearby.size:
            continue
        error = np.square(colors[nearby] - guide[row, col]).mean(axis=1)
        error += 1.2 * distance[nearby] + .09 * np.abs(xs[nearby] - col)
        if depth_guide is not None:
            error += 500 * np.abs(depth_guide[ys[nearby], xs[nearby]] - depth_guide[row, col])
        best = nearby[int(error.argmin())]
        sy, sx = ys[best], xs[best]
        tile = detail[sy-radius:sy+radius+1, sx-radius:sx+radius+1]
        weight = weights * patch_mask
        result[target] += tile * weight[..., None]
        total[target] += weight
    drawn = missing & (total > .01)
    fade = np.minimum(1, rim_distance[drawn] / 10)
    blend = np.minimum(1, rim_distance[missing] / 9)[:, None]
    smooth[missing] = np.rint(smooth[missing] * (1 - blend) + guide[missing] * blend).astype(np.uint8)
    value = smooth[drawn] + .9 * fade[:, None] * result[drawn] / total[drawn, None]
    smooth[drawn] = np.rint(value).clip(0, 255).astype(np.uint8)
    return smooth


def horizontal_guide(plate, missing, fallback):
    """Bridge each hidden horizontal span with the nearest genuinely visible colors."""
    _, width = missing.shape
    x = np.broadcast_to(np.arange(width), missing.shape)
    left = np.maximum.accumulate(np.where(missing, -1, x), axis=1)
    right = np.minimum.accumulate(np.where(missing, width, x)[:, ::-1], axis=1)[:, ::-1]
    y, column = np.nonzero(missing & ((left >= 0) | (right < width)))
    lo, hi = left[y, column], right[y, column]
    known = (~missing).astype(np.float32)
    source = cv2.GaussianBlur(plate * known[..., None], (1, 5), 0)
    weight_sum = cv2.GaussianBlur(known, (1, 5), 0)
    source /= np.maximum(weight_sum[..., None], 1e-6)
    lo_color = source[y, np.maximum(lo, 0)]
    hi_color = source[y, np.minimum(hi, width - 1)]
    weight = (column - lo) / np.maximum(1, hi - lo)
    weight[lo < 0] = 1
    weight[hi >= width] = 0
    guide = fallback.astype(np.float32)
    guide[y, column] = lo_color * (1 - weight[:, None]) + hi_color * weight[:, None]
    return guide


def seam_mask(plate, donor_index):
    """Flag unusually strong boundaries between adjacent verified donors."""
    seam = np.zeros(donor_index.shape, bool)
    colors = plate.astype(np.int16)
    for a, b in ((np.s_[:, 1:], np.s_[:, :-1]), (np.s_[1:, :], np.s_[:-1, :])):
        switch = (donor_index[a] > 0) & (donor_index[b] > 0) & (donor_index[a] != donor_index[b])
        sharp = np.abs(colors[a] - colors[b]).mean(axis=2) > 16
        seam[a] |= switch & sharp
        seam[b] |= switch & sharp
    return seam


def repair_background(reference, target_mask, donors, margin_px, texture, surface_donors=(), *, relative_depth=None):
    """Return a plate, evidence maps and accepted donor IDs at the reference dimensions."""
    hole = grow_mask(target_mask, margin_px)
    if hole.all() or not hole.any():
        raise ValueError("Нужна непустая маска с видимым фоном вокруг.")
    rim = grow_mask(hole, 14) & ~hole
    aligned = []
    for index, image, mask in donors:
        fit = align_donor(reference, image, grow_mask(mask, margin_px + 2), hole, rim)
        if fit is not None:
            corrected, valid, error = fit
            if (hole & valid).any():
                aligned.append((error, index, corrected, valid))
    aligned.sort(key=lambda row: (row[0], row[1]))
    plate, reliable, seen, donor_index = observed_fill(reference, hole, [row[1:] for row in aligned])
    surfaces = transfer_surfaces(plate, reference, hole, reliable, donor_index, surface_donors)
    missing = hole & ~reliable
    seams = seam_mask(plate, donor_index)
    depth_guide = background_depth_guide(relative_depth, hole) if texture and missing.any() else None
    result = spatial_fill(plate, missing, texture, depth_guide)
    if texture and seams.any():
        # Blend only at donor boundaries. Both the original exterior and the donor texture elsewhere stay sharp.
        band = grow_mask(seams, 2) & reliable
        smoothed = cv2.bilateralFilter(result, 5, 28, 2)
        result[band] = np.rint(.55 * result[band] + .45 * smoothed[band]).astype(np.uint8)
    if margin_px:
        distance = cv2.distanceTransform(hole.astype(np.uint8), cv2.DIST_L2, 3)
        alpha = (distance[hole] / min(margin_px, 4)).clip(0, 1)[:, None]
        result[hole] = np.rint(result[hole] * alpha + reference[hole] * (1 - alpha)).astype(np.uint8)
    return result, hole, missing | (grow_mask(seams, 2) & hole), seen, donor_index, [
        {"index": row[1], "rimError": round(row[0], 2)} for row in aligned
    ], surfaces
