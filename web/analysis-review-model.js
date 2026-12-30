/** Cap rendered results and user-entered review data independently of the source length. */
export const SEARCH_LIMIT = 40;
export const REVIEW_LIMIT = 8;
export const NOTE_LIMIT = 50;

const searchable = value => value.normalize("NFKC").toLowerCase().replace(/ё/g, "е");
const validTime = value => Number.isSafeInteger(value) && value >= 0;

/** Project transcript and measured visual evidence onto the media's time axis. */
export function buildSearchIndex(report) {
  const index = [];
  const seen = new Set();
  function add(kind, timeMs, endMs, text, details = {}) {
    if (!validTime(timeMs) || typeof text !== "string" || !text.trim()) return;
    const normalized = searchable(text);
    const key = JSON.stringify([kind, timeMs, details.trackId ?? details.box ?? null, normalized]);
    if (seen.has(key)) return;
    seen.add(key);
    index.push({kind, timeMs, endMs, text, ...details, normalized});
  }
  for (const cue of report?.segments ?? []) add("speech", cue.startMs, cue.endMs, cue.text);
  const tracks = report?.objectTimeline ?? [];
  for (const clip of tracks) {
    add("object", clip.startMs, clip.endMs, clip.label, {
      trackId: clip.id ?? clip.trackId, box: clip.representative?.timeMs === clip.startMs ? clip.representative.box : undefined,
    });
  }
  for (const frame of report?.sceneEvidence?.frames ?? []) {
    for (const line of frame.text ?? []) add("text", frame.timeMs, line.endMs, line.text, {box: line.box});
    if (tracks.length) continue;
    for (const object of frame.objects ?? []) add("object", frame.timeMs, undefined, object.label, {box: object.box});
  }
  return index.sort((a, b) => a.timeMs - b.timeMs);
}

/** Count the requested evidence class before paging, retaining source time order. */
export function searchAnalysis(index, query, {kind = "", offset = 0} = {}) {
  const words = searchable(query).trim().split(/\s+/u).filter(Boolean);
  if (!words.length) return {items: [], total: 0};
  const items = [];
  let total = 0;
  for (const row of index) {
    if (kind && row.kind !== kind) continue;
    if (!words.every(word => row.normalized.includes(word))) continue;
    total++;
    if (total > offset && items.length < SEARCH_LIMIT) {
      const {normalized, ...item} = row;
      items.push(item);
    }
  }
  return {items, total};
}

/** Keep interval validation aligned with either a measured media duration or a known timecode. */
export function reviewDuration(report) {
  const dataDuration = report?.durationMs;
  const videoDuration = report?.videoEvidence?.editorTimeline?.durationMs;
  let end = Math.max(validTime(dataDuration) ? dataDuration : 0, validTime(videoDuration) ? videoDuration : 0);
  // The timed evidence is a fallback for older reports without a duration.
  if (end) return end;
  for (const cue of report?.segments ?? []) if (validTime(cue.endMs)) end = Math.max(end, cue.endMs);
  for (const frame of report?.sceneEvidence?.frames ?? []) if (validTime(frame.timeMs)) end = Math.max(end, frame.timeMs + 1);
  return end;
}

/** Validate the whole patch against the baseline before a proposal or commit can change any cue. */
export function reviewEdits(segments, edits) {
  if (!Array.isArray(edits) || edits.length < 1 || edits.length > REVIEW_LIMIT) return null;
  const byStart = new Map(segments.map(cue => [cue.startMs, cue]));
  const seen = new Set();
  const validated = [];
  for (const edit of edits) {
    if (!edit) return null;
    const {startMs, before, text} = edit;
    const cue = byStart.get(startMs);
    if (!cue || cue.text !== before || seen.has(startMs) ||
        typeof text !== "string" || text.length > 5000 || /[\u0000-\u0008\u000e-\u001f]/u.test(text)) return null;
    const normalized = text.trim().replace(/\s+/gu, " ");
    if (!normalized || normalized === before) return null;
    seen.add(startMs);
    validated.push({startMs, endMs: cue.endMs, before, text: normalized});
  }
  return validated.sort((a, b) => a.startMs - b.startMs);
}

/** Regenerate edited text without exposing word offsets or recognizer evidence for the old wording. */
export function changeDraftCues(segments, edits, originals = new Map()) {
  const changes = new Map(edits.map(edit => [edit.startMs, edit.text]));
  return segments.map(cue => {
    if (!changes.has(cue.startMs)) return cue;
    const text = changes.get(cue.startMs);
    const original = originals.get(cue.startMs);
    if (original?.text === text) return original;
    const updated = {...cue, asrText: cue.asrText ?? cue.text, text};
    for (const key of ["asrCorrection", "personMentions", "words", "isQuestion"]) delete updated[key];
    return updated;
  });
}

/** Omit redundant digits in compact labels while retaining exact source milliseconds. */
export function reviewTimecode(ms, compact = false) {
  const seconds = Math.floor(ms / 1000);
  const minutes = String(Math.floor(seconds / 60)).padStart(compact ? 1 : 2, "0");
  const whole = String(seconds % 60).padStart(2, "0");
  const milliseconds = String(ms % 1000).padStart(3, "0");
  const fraction = compact ? milliseconds.replace(/0+$/, "") : milliseconds;
  return minutes + ":" + whole + (fraction ? "." + fraction : "");
}
