"""Find a seeded identity away from the previous position and across shot cuts."""

from dataclasses import dataclass

import cv2
import numpy as np

from voice_studio.vision.character_profile_features import compare_regions, prepare_view_regions
from voice_studio.vision.character_tracking import clip_candidate, color_cut, palette
from voice_studio.vision.track_clarity_plan import overlap
from voice_studio.vision.track_clarity_worker import inner_patch, patch_signature, pixel_box


SCALES = (.42, .56, .73, .87, 1, 1.17, 1.39, 1.66)
MIN_SCORE = .73
SCALE_CHANGE_MIN_SCORE = .80
MIN_PALETTE = .52
WEAK_MATCH_MIN_PALETTE = .70
AMBIGUITY_MARGIN = .075
EVIDENCE_SIZE = (42, 28)


@dataclass(slots=True)
class Appearance:
    """Texture and color layout from the interior of an observed box."""

    texture: np.ndarray
    color_layout: np.ndarray
    histogram: np.ndarray


@dataclass(slots=True)
class Reference:
    """An immutable labeled view and its prepared templates for each search size."""

    time_ms: int
    appearance: Appearance
    templates: list
    area: float
    regions: list


def describe_appearance(image, gray, bounds):
    """Describe an observed interior, requiring enough structure to compare it."""
    texture = patch_signature(gray, bounds)
    if texture is None:
        return None
    crop = inner_patch(image, bounds)
    resized = cv2.resize(crop, EVIDENCE_SIZE, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    layout = cv2.GaussianBlur(lab, (5, 5), 0)[:, :, 1:].copy()
    return Appearance(texture, layout, palette(image, bounds))


def appearance_similarity(reference, candidate):
    """Combine structure, spatial color and palette rather than admitting a color-only match."""
    texture = max(0., float(np.vdot(reference.texture, candidate.texture)))
    difference = cv2.norm(reference.color_layout, candidate.color_layout, cv2.NORM_L1)
    layout = max(0., 1 - difference / (42 * 2 * EVIDENCE_SIZE[0] * EVIDENCE_SIZE[1]))
    palette_match = 1 - cv2.compareHist(reference.histogram, candidate.histogram, cv2.HISTCMP_BHATTACHARYYA)
    return .59 * texture + .26 * layout + .15 * palette_match, texture, palette_match


def _template_scales(gray, bounds):
    """Prepare shared reference rasters for the bounded scale pyramid once per scan."""
    original = inner_patch(gray, bounds)
    width, height = bounds[2:]
    raster_h, raster_w = gray.shape
    for scale in SCALES:
        w, h = width * scale, height * scale
        tw, th = round(.86 * w), round(.86 * h)
        if 12 <= tw <= raster_w and 12 <= th <= raster_h and min(w, h) >= 14:
            template = cv2.resize(original, (tw, th), interpolation=cv2.INTER_LINEAR)
            yield float(w), float(h), template


def _reference(stamp, image, box, regions, *, search):
    """Build a measured view that can propose a match or veto a lookalike."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    bounds = pixel_box(box, gray.shape)
    appearance = describe_appearance(image, gray, bounds)
    if appearance is None:
        return None
    templates = list(_template_scales(gray, bounds)) if search else []
    return Reference(stamp, appearance, templates, float(bounds[2] * bounds[3]), regions)


def _proposals(gray, references):
    """Find the strongest positions in the whole raster at each reference scale."""
    for reference in references:
        for width, height, template in reference.templates:
            th, tw = template.shape
            if th > gray.shape[0] or tw > gray.shape[1]:
                continue
            scores = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
            for _ in range(2):
                _, peak, _, (x, y) = cv2.minMaxLoc(scores)
                if peak < .60:
                    break
                yield peak, [x - (width - tw) / 2, y - (height - th) / 2, width, height]
                rx, ry = max(1, tw // 2), max(1, th // 2)
                scores[max(0, y - ry):y + ry + 1, max(0, x - rx):x + rx + 1] = -1


def accepts_appearance_match(score, texture, palette_match, reference_area, candidate_area):
    """Use stronger evidence for large resizes and stronger color agreement for weak matches."""
    ratio = min(reference_area, candidate_area) / max(reference_area, candidate_area)
    minimum_score = MIN_SCORE if ratio >= .61 else SCALE_CHANGE_MIN_SCORE
    minimum_palette = MIN_PALETTE if score >= SCALE_CHANGE_MIN_SCORE else WEAK_MATCH_MIN_PALETTE
    return score >= minimum_score and texture >= .65 and palette_match >= minimum_palette


def _rank_matches(image, box, matches):
    """Resolve close passing candidates using detail agreement while keeping their original scores."""
    best, raw_score = None, 0.
    for score, view in matches:
        raw_score = max(raw_score, score)
        bonus, evidence = compare_regions(image, box, view.regions) if view.regions else (0., None)
        rank = score + bonus
        if best is None or (rank, view.time_ms) > (best[0], best[2].time_ms):
            best = (rank, score, view, evidence)
    return best, raw_score


def _distractor_wins(image, box, appearance, distractors, raw_score, rank):
    """Keep the ordinary lookalike veto and respect verified details on counterexamples."""
    for view in distractors:
        score, _, _ = appearance_similarity(view.appearance, appearance)
        if score < .65:
            continue
        if raw_score - score < AMBIGUITY_MARGIN:
            return True
        if view.regions:
            bonus, _ = compare_regions(image, box, view.regions)
            if bonus and rank - (score + bonus) < AMBIGUITY_MARGIN:
                return True
    return False


def _select_candidate(candidates):
    """Use the extra evidence only to settle a tie between distinct locations."""
    candidates.sort(key=lambda entry: -entry[0])
    base_score, _, base = candidates[0]
    contenders = [candidates[0]]
    for candidate in candidates[1:]:
        score, _, row = candidate
        if base_score - score >= AMBIGUITY_MARGIN:
            break
        if overlap(base["box"], row["box"]) < .36:
            contenders.append(candidate)
    _, rank, best = max(contenders, key=lambda entry: entry[1])
    for _, other_rank, other in contenders:
        if rank - other_rank < AMBIGUITY_MARGIN and overlap(best["box"], other["box"]) < .36:
            return None, "ambiguous"
    return best, "candidate"


def _match(image, references, distractors):
    """Verify a proposal and withhold ties between locations or between profiles."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    dimensions = np.array([width, height, width, height])
    candidates = []
    proposed_boxes = []
    vetoed = False
    for _, pixel in sorted(_proposals(gray, references), key=lambda row: -row[0])[:24]:
        clipped = clip_candidate(np.asarray(pixel), dimensions)
        if clipped is None:
            continue
        box = (clipped / dimensions).tolist()
        if any(overlap(box, prior) >= .88 for prior in proposed_boxes):
            continue
        proposed_boxes.append(box)
        candidate = describe_appearance(image, gray, clipped)
        if candidate is None:
            continue
        area = float(clipped[2] * clipped[3])
        matches = []
        for view in references:
            score, texture, color = appearance_similarity(view.appearance, candidate)
            if accepts_appearance_match(score, texture, color, view.area, area):
                matches.append((score, view))
        if not matches:
            continue
        (rank, score, view, evidence), raw_score = _rank_matches(image, box, matches)
        if _distractor_wins(image, box, candidate, distractors, raw_score, rank):
            vetoed = True
            continue
        row = {"box": [round(value, 5) for value in box], "score": round(score, 4),
               "referenceFrameMs": view.time_ms, "basis": "profile-reidentified"}
        if evidence and evidence["scores"]:
            row["featureEvidence"] = evidence
        candidates.append((round(raw_score, 4), round(rank, 4), row))
    if not candidates:
        return None, "distractor" if vetoed else "unseen"
    return _select_candidate(candidates)


def _sightings(candidates, cuts, step_ms):
    """Require a nearby observation on the same side of a detected cut."""
    spans = []
    start = 0
    while start < len(candidates):
        if candidates[start] is None:
            start += 1
            continue
        end = start + 1
        while end < len(candidates):
            prior, current = candidates[end - 1], candidates[end]
            if (current is None or end in cuts or current["timeMs"] - prior["timeMs"] > step_ms * 1.6
                    or overlap(prior["box"], current["box"]) < .26):
                break
            end += 1
        if end - start >= 2:
            spans.append(candidates[start:end])
        start = end
    return spans


def _appearance_matcher(positive_views, negative_views, positive_regions, negative_regions):
    """Bind the proposed visual views without learning from automatic matches."""
    references = [_reference(*view, regions, search=True)
                  for view, regions in zip(positive_views, positive_regions, strict=True)]
    distractors = [_reference(*view, regions, search=False)
                   for view, regions in zip(negative_views, negative_regions, strict=True)]
    if any(ref is None or not ref.templates for ref in references):
        raise ValueError("An identity reference is too small or uniform for this search.")
    if any(ref is None for ref in distractors):
        raise ValueError("A distractor reference is too small or uniform for this search.")
    return lambda image: _match(image, references, distractors)


def search_character_frames(frames, positive_views, negative_views, *, step_ms, profile_kind="appearance",
                            frame_limit=1440, positive_labels=None, negative_labels=None):
    """Scan timed frames for measured appearances using one anchored identity."""
    details = {}
    if profile_kind == "face":
        from voice_studio.vision.character_face_reidentification import FaceProfileMatcher

        match = FaceProfileMatcher(positive_views, negative_views, frame_limit).match
    else:
        positive_regions, references = prepare_view_regions(
            positive_views, positive_labels if positive_labels is not None else [{}] * len(positive_views),
        )
        negative_regions, distractors = prepare_view_regions(
            negative_views, negative_labels if negative_labels is not None else [{}] * len(negative_views),
        )
        if references or distractors:
            details["visualFeatures"] = {"version": 1, "references": references, "distractors": distractors}
        match = _appearance_matcher(positive_views, negative_views, positive_regions, negative_regions)
    candidates, inspected = [], []
    cuts = set()
    previous_preview = None
    for stamp, image in frames:
        candidate, state = match(image)
        preview = cv2.resize(image, (48, 28), interpolation=cv2.INTER_AREA) if candidate else None
        if previous_preview is not None and preview is not None and color_cut(previous_preview, preview):
            cuts.add(len(candidates))
        previous_preview = preview
        candidates.append({**candidate, "timeMs": stamp} if candidate else None)
        inspected.append((stamp, state))
    spans = _sightings(candidates, cuts, step_ms)
    accepted = {row["timeMs"]: row for span in spans for row in span}
    automatic = len(accepted)
    unconfirmed = sum(state == "candidate" and stamp not in accepted for stamp, state in inspected)
    for stamp, _, box in positive_views:
        accepted[stamp] = {"timeMs": stamp, "box": box, "basis": "anchor"}
    return {
        **details,
        "status": "scan-complete" if inspected else "anchors-only",
        "samples": [accepted[stamp] for stamp in sorted(accepted)],
        "sightings": [{"firstFrameMs": span[0]["timeMs"], "lastFrameMs": span[-1]["timeMs"],
                       "measuredFrames": len(span)} for span in spans],
        "scan": {"stepMs": step_ms, "sampledFrames": len(inspected), "automaticFrames": automatic,
                 "ambiguousFrames": sum(state == "ambiguous" for _, state in inspected),
                 "distractorFrames": sum(state == "distractor" for _, state in inspected),
                 "unconfirmedFrames": unconfirmed, "hardCutBreaks": len(cuts)},
    }
