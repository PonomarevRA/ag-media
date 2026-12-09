"""Project saved visual-speaker observations onto bounded transcript intervals."""

from collections import Counter, defaultdict

from voice_studio.core.media_limits import MAX_SOURCE_MS, MAX_TRANSCRIPT_CUES
from voice_studio.vision.track_clarity_plan import normalized_box

MAX_WINDOW_MS = 120_000
MAX_PAGE_CUES = 100
MAX_CUE_DETAILS = 16
MAX_CUE_TEXT = 512


def evidence_window(report, start_ms, end_ms, limit, offset):
    """Validate an absolute half-open window and a bounded page."""
    duration = report.get("durationMs")
    if type(duration) is not int or not 0 < duration <= MAX_SOURCE_MS:
        raise ValueError("Нужна длительность анализа в миллисекундах.")
    if type(start_ms) is not int or not 0 <= start_ms < duration:
        raise ValueError("Начало интервала должно быть внутри исходника.")
    if end_ms is None:
        end_ms = min(start_ms + MAX_WINDOW_MS, duration)
    if type(end_ms) is not int or not start_ms < end_ms <= min(start_ms + MAX_WINDOW_MS, duration):
        raise ValueError("Нужен интервал внутри исходника длительностью до 120 секунд.")
    if type(limit) is not int or not 1 <= limit <= MAX_PAGE_CUES or type(offset) is not int or offset < 0:
        raise ValueError("Лимит должен быть от 1 до 100, а смещение неотрицательным.")
    for rows in (report["segments"], report.get("speechTurns")):
        if isinstance(rows, list) and len(rows) > MAX_TRANSCRIPT_CUES:
            raise ValueError("Число фраз или голосовых интервалов превышает лимит анализа.")
    return start_ms, end_ms


def _rows(value):
    """Ignore absent optional row collections and malformed individual entries."""
    return (row for row in value if isinstance(row, dict)) if isinstance(value, list) else ()


def _span(row, start, end):
    """Clip a saved interval to source-clock query bounds."""
    left, right = row.get("startMs"), row.get("endMs")
    if type(left) is not int or type(right) is not int or left < 0:
        return None
    left, right = max(start, left), min(end, right)
    return (left, right) if left < right else None


def _face_id(value):
    """Accept the positive integer IDs and legacy numeric strings used by the timeline."""
    if isinstance(value, str) and value.isascii() and value.isdecimal() and len(value) <= 9:
        value = int(value)
    return value if type(value) is int and value > 0 else None


def _raw_label(value):
    """Keep the reported audio label without assigning it to a visible person."""
    if type(value) is int:
        return value
    return value[:80] if isinstance(value, str) and value else None


def _details(rows, start, end, kind):
    """Clip and bound compact audio or explicit visual observations for one cue."""
    output, omitted = [], 0
    for row in rows:
        if not (span := _span(row, start, end)):
            continue
        if len(output) == MAX_CUE_DETAILS:
            omitted += 1
            continue
        detail = {"startMs": span[0], "endMs": span[1]}
        if kind == "turn":
            detail["rawSpeaker"] = _raw_label(row.get("speaker"))
        elif kind == "overlap":
            speakers = row.get("speakers")
            detail["rawSpeakers"] = [] if not isinstance(speakers, list) else [
                label for value in speakers[:MAX_CUE_DETAILS] if (label := _raw_label(value)) is not None
            ]
        else:
            basis = row.get("basis")
            detail.update(faceId=_face_id(row.get("faceId")), track=_face_id(row.get("track")),
                          basis=basis[:80] if isinstance(basis, str) else None)
        output.append(detail)
    return output, omitted


def _frame_observation(frame, activity_scored, time_ms):
    """Separate measured empty frames from unscored or malformed activity rows."""
    if not isinstance(frame, list):
        return "unknown", None
    if not frame:
        return "noFace", None
    active = []
    for hit in frame:
        if not isinstance(hit, list) or len(hit) < 6 or not (box := normalized_box(hit[1:5])):
            return "unknown", None
        track = _face_id(hit[0])
        face = _face_id(hit[6]) if len(hit) >= 7 else track
        if track is None or face is None or type(hit[5]) not in (int, bool) or hit[5] not in (0, 1):
            return "unknown", None
        if hit[5] and activity_scored:
            active.append({"timeMs": time_ms, "faceId": face, "track": track, "box": box,
                           "basis": "sampled-timeline"})
    if activity_scored is False:
        return "unscoredFace", None
    if active:
        return "activeFace", active[0] if len(active) == 1 else None
    # The saved zero flag covers both negative scores and offsets with no score.
    return "faceWithoutActive", None


def _sampled_timeline(evidence, start, end):
    """Build a bounded source-clock grid and use coverage to interpret empty samples."""
    timeline = evidence.get("timeline")
    if not isinstance(timeline, dict):
        return None, 0, []
    frames, step = timeline.get("frames"), timeline.get("stepMs")
    if not isinstance(frames, list) or type(step) is not int or step < 1:
        return None, 0, []
    coverage = evidence.get("activityCoverage")
    windows = []
    if isinstance(coverage, dict):
        for row in _rows(coverage.get("windows")):
            left, covered, right = row.get("startMs"), row.get("coveredEndMs"), row.get("endMs")
            if (row.get("status") in ("ok", "partial")
                    and all(type(value) is int for value in (left, covered, right))
                    and 0 <= left < covered <= right):
                windows.append((left, covered))
    windows.sort()
    estimated = timeline.get("estimatedFrames")
    estimated = {index for index in estimated if type(index) is int} if isinstance(estimated, list) else set()
    stages = evidence.get("stages")
    activity_scored = isinstance(stages, dict) and stages.get("light-asd") in ("ok", "partial")
    first = (start + step - 1) // step
    past_last = (end + step - 1) // step
    observations, window = [], 0
    for index in range(first, past_last):
        time_ms = index * step
        while window < len(windows) and windows[window][1] <= time_ms:
            window += 1
        if (index >= len(frames) or index in estimated or window == len(windows)
                or time_ms < windows[window][0]):
            observations.append(("unknown", None))
        else:
            observations.append(_frame_observation(frames[index], activity_scored, time_ms))
    return step, first, observations


def _timeline_evidence(grid, start, end, preferred_faces=()):
    """Count sampled evidence and select only a unique active-face observation."""
    step, first, observations = grid
    if step is None:
        return {"status": "unavailable", "stepMs": None, "sampledFrames": 0}, None
    left = (start + step - 1) // step - first
    right = (end + step - 1) // step - first
    counts = Counter()
    representative = None
    for state, sample in observations[left:right]:
        counts[state] += 1
        if sample is not None and representative is None and (not preferred_faces or sample["faceId"] in preferred_faces):
            representative = sample
    expected = right - left
    measured = expected - counts["unknown"]
    status = "unobserved" if not measured else "partial" if measured < expected else "observed"
    return {"status": status, "stepMs": step, "expectedFrames": expected,
            "sampledFrames": measured, "unknownFrames": counts["unknown"],
            "noFaceFrames": counts["noFace"], "faceWithoutActiveFrames": counts["faceWithoutActive"],
            "activeFaceFrames": counts["activeFace"], "unscoredFaceFrames": counts["unscoredFace"]}, representative


def project_speaker_evidence(report, source_sha256, start, end, limit, offset):
    """Project observed facts without validating identities or creating editorial links."""
    evidence = report.get("videoEvidence")
    evidence = evidence if isinstance(evidence, dict) else {}
    grid = _sampled_timeline(evidence, start, end)
    visible = defaultdict(list)
    for row in _rows(evidence.get("visibleSpeechIntervals")):
        cue_start = row.get("cueStartMs")
        if type(cue_start) is int and _face_id(row.get("faceId")) and _span(row, start, end):
            visible[cue_start].append(row)
    turns = [row for row in _rows(report.get("speechTurns")) if _span(row, start, end)]
    eligible = [row for row in _rows(report["segments"]) if _span(row, start, end)]
    eligible.sort(key=lambda row: (row["startMs"], row["endMs"]))
    cues, with_visual = [], 0
    for index, cue in enumerate(eligible):
        left, right = _span(cue, start, end)
        face = _face_id(cue.get("visualFace"))
        intervals = visible.get(cue["startMs"], ())
        with_visual += int(bool(face or any(_span(row, left, right) for row in intervals)))
        if not offset <= index < offset + limit:
            continue
        local, omitted_local = _details(intervals, left, right, "visible")
        audio, omitted_audio = _details(turns, left, right, "turn")
        overlaps, omitted_overlaps = _details(_rows(cue.get("overlaps")), left, right, "overlap")
        preferred_faces = {row["faceId"] for row in local}
        if face:
            preferred_faces.add(face)
        timeline, sample = _timeline_evidence(grid, left, right, preferred_faces)
        text = cue.get("text")
        row = {"startMs": cue["startMs"], "endMs": cue["endMs"], "windowStartMs": left, "windowEndMs": right,
               "text": text[:MAX_CUE_TEXT] if isinstance(text, str) else "",
               "rawSpeaker": _raw_label(cue.get("rawSpeaker")), "speaker": _raw_label(cue.get("speaker")),
               "visualFace": face, "overlap": cue.get("overlap") is True, "audioTurns": audio,
               "audioOverlaps": overlaps, "visibleSpeechIntervals": local, "timeline": timeline,
               "omitted": {"audioTurns": omitted_audio, "audioOverlaps": omitted_overlaps,
                           "visibleSpeechIntervals": omitted_local}}
        if sample is not None:
            row["activeFaceSample"] = sample
        cues.append(row)
    timeline, _ = _timeline_evidence(grid, start, end)
    return {"sourceSha256": source_sha256, "durationMs": report["durationMs"], "startMs": start, "endMs": end,
            "cueCount": len(eligible), "cuesWithVisualAttribution": with_visual,
            "cuesWithoutVisualAttribution": len(eligible) - with_visual, "timeline": timeline,
            "hasSpeechTurns": isinstance(report.get("speechTurns"), list), "cues": cues,
            "nextOffset": offset + len(cues) if offset + len(cues) < len(eligible) else None,
            "meaning": "saved observations; attribution coverage is not speaker accuracy"}
