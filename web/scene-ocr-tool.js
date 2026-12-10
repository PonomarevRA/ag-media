/** Publish a bounded page of OCR frame choices without exposing raw recognition jobs. */

export const OCR_SELECTION_PAGE_LIMIT = 10;
export const OCR_SELECTION_KINDS = ["all", "screen", "track", "lifetime"];
const modes = new Set(["legacy", "quality"]);
const screenLabels = new Set(["laptop", "tv", "cell phone"]);

const timestamp = value => Number.isSafeInteger(value) && value >= 0;
const unit = value => Number.isFinite(value) && value >= 0 && value <= 1;
const compact = value => Math.round(value * 10_000) / 10_000;

/** Retain measured crop heuristics in their published units. */
function cropQuality(value) {
  const keys = ["score", "sharpness", "contrast", "strokeSupport", "brightFlat"];
  if (!keys.every(key => unit(value?.[key]))) return null;
  const quality = Object.fromEntries(keys.map(key => [key, compact(value[key])]));
  const height = value.glyphHeightPx;
  return {...quality, glyphHeightPx: Number.isFinite(height) && height > 0 && height <= 32_768 ? compact(height) : null};
}

/** Copy source-relative display corners and whether the candidate was scheduled for OCR. */
function screenCandidate(row, selectionMode, windowStartMs) {
  if (!screenLabels.has(row.label) || typeof row.selected !== "boolean" ||
      !Array.isArray(row.corners) || row.corners.length !== 4 ||
      !row.corners.every(point => Array.isArray(point) && point.length === 2 && point.every(unit))) return null;
  return {kind: "screen", timeMs: row.timeMs, selectionMode, label: row.label,
    selected: row.selected, corners: row.corners.map(point => point.map(compact)),
    ...(timestamp(row.shot) && {shot: row.shot}),
    ...(timestamp(windowStartMs) && {windowStartMs})};
}

/** Distinguish the ranked sample, the scheduled verification frames and the confirmed reading. */
function trackCandidate(row, selectionMode) {
  if (!timestamp(row.firstObservedMs) || !Number.isSafeInteger(row.candidateCount) ||
      row.candidateCount < 1 || !Array.isArray(row.selectedTimeMs)) return null;
  const verified = row.verified === true && timestamp(row.readingMs);
  return {kind: "track", timeMs: row.timeMs, selectionMode, firstObservedMs: row.firstObservedMs,
    selectedTimeMs: row.selectedTimeMs.filter(timestamp).slice(0, 5), candidateCount: row.candidateCount,
    label: typeof row.label === "string" ? row.label.slice(0, 160) : null,
    verified, ...(verified && {readingMs: row.readingMs})};
}

/** Collect only valid time-bounded measurements from the requested evidence groups. */
export function ocrFrameSelectionPage(report, {kind = "all", start_ms = 0, end_ms = Infinity,
  offset = 0, limit = OCR_SELECTION_PAGE_LIMIT} = {}) {
  if (kind === "lifetime") return textLifetimePage(report, start_ms, end_ms, offset, limit);
  const screen = report?.sceneEvidence?.screenPerspectiveOcr;
  const track = report?.trackRefinement?.ocrFrameSelection;
  const candidates = [];
  let measured = false;

  function collect(rows, mode, serialize, windowStartMs) {
    if (!modes.has(mode) || !Array.isArray(rows)) return;
    measured = true;
    for (const row of rows) {
      if (!timestamp(row?.timeMs) || row.timeMs < start_ms || row.timeMs >= end_ms) continue;
      const quality = cropQuality(row.quality);
      const evidence = quality && serialize(row, mode, windowStartMs);
      if (evidence) candidates.push({...evidence, quality});
    }
  }

  if (kind !== "track" && screen) {
    const windows = Array.isArray(screen.windows) ? screen.windows : [screen];
    for (const window of windows) collect(window?.considered, window?.selectionMode, screenCandidate, window?.startMs);
  }
  if (kind !== "screen") collect(track?.samples, track?.selectionMode, trackCandidate);
  candidates.sort((a, b) => a.timeMs - b.timeMs);
  const items = candidates.slice(offset, offset + Math.min(limit, OCR_SELECTION_PAGE_LIMIT));
  const next = offset + items.length;
  return {kind, status: measured ? "ok" : report ? "not-measured" : "no-report", sourceTime: "milliseconds",
    coordinates: "normalized-source-frame", scoreKind: "crop-quality-heuristic",
    ...(report?.analysisComplete === false && {analysisComplete: false}),
    total: candidates.length, items, nextOffset: next < candidates.length ? next : null};
}

/** Page proven reading times and visual bounds without presenting inferred text as OCR. */
function textLifetimePage(report, start, end, offset, limit) {
  const tracking = report?.sceneEvidence?.textTrackContinuation;
  const groups = Array.isArray(tracking?.windows) ? tracking.windows : tracking ? [tracking] : [];
  const rows = [];
  for (const group of groups) {
    if (!Array.isArray(group?.tracks)) continue;
    for (const track of group.tracks) {
      if (!timestamp(track?.readingMs) || track.readingMs < start || track.readingMs >= end ||
          !timestamp(track.lastVisibleMs) || typeof track.text !== "string") continue;
      rows.push({
        kind: "lifetime", text: track.text.slice(0, 160), readingMs: track.readingMs,
        lastReadingMs: timestamp(track.lastReadingMs) ? track.lastReadingMs : track.readingMs,
        lastVisibleMs: track.lastVisibleMs,
        endMs: timestamp(track.endMs) ? track.endMs : null,
        patchLostByMs: timestamp(track.patchLostByMs) ? track.patchLostByMs : null,
        endReason: typeof track.endReason === "string" ? track.endReason.slice(0, 50) : null,
        endEvidence: typeof track.endEvidence === "string" ? track.endEvidence.slice(0, 50) : null,
      });
    }
  }
  rows.sort((a, b) => a.readingMs - b.readingMs);
  const items = rows.slice(offset, offset + Math.min(limit, OCR_SELECTION_PAGE_LIMIT));
  const next = offset + items.length;
  const qualified = groups.some(group => ["ok", "partial", "no-anchors"].includes(group?.status));
  return {
    kind: "lifetime", status: qualified ? "ok" : report ? "not-measured" : "no-report",
    sourceTime: "milliseconds", total: rows.length, items, nextOffset: next < rows.length ? next : null,
  };
}
