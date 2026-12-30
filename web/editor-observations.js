import {uiText} from "./i18n.js";
import {visibleSceneFrames} from "./video-scene.js";
import {estimatedGaze, gazeLabel} from "./face-motion-overlay.js";

const inks = ["#71e9fa", "#ffd579", "#a1efb5", "#d0baff", "#ffacbf"];
const validBox = box => Array.isArray(box) && box.length === 4 && box.every(Number.isFinite) && box[2] > 0 && box[3] > 0;

// A sparse report cannot establish uninterrupted presence across a long gap.
const MAX_LINK_MS = 1000;

/** Carry known scene boundaries into independent face pages without keeping old video frames. */
function shotBoundaries(data, frames) {
  const starts = new Set(data?.sceneEvidence?.shotStartsMs ?? []);
  for (const shot of data?.videoEvidence?.editorTimeline?.shots ?? []) starts.add(shot.startMs);
  for (let i = 1; i < frames.length; i++) {
    const frame = frames[i], previous = frames[i - 1];
    if (frame.shot != null && previous.shot != null && frame.shot !== previous.shot) starts.add(frame.timeMs);
  }
  return [...starts].filter(Number.isFinite).sort((a,b) => a-b);
}

/** Number actual detector checks, including negative results but excluding OCR-only frames. */
function detectorClock(frames, cuts = []) {
  const checks = new Map();
  const ordered = frames.filter(frame => frame.objectChecked !== false &&
    (frame.objectChecked === true || Array.isArray(frame.objects))).sort((a,b) => a.timeMs - b.timeMs);
  let shot = 0;
  for (const frame of ordered) {
    while (cuts[shot] <= frame.timeMs) shot++;
    if (Number.isInteger(frame.timeMs) && !checks.has(frame.timeMs)) {
      checks.set(frame.timeMs, {index: checks.size, shot, source: frame.shot});
    }
  }
  return checks;
}

/** Extend an existing run, retaining only the two source-time endpoints on the axis. */
function connect(runs, startMs, endMs) {
  const last = runs.at(-1);
  if (last?.endMs === startMs) last.endMs = endMs;
  else runs.push({startMs, endMs});
}

/** Face pages carry explicit half-open validity intervals. Never bridge a page or a missing frame. */
function contourRuns(samples, cuts) {
  const runs = [];
  let boundary = 0;
  for (let i = 1; i < samples.length; i++) {
    const previous = samples[i - 1], current = samples[i];
    while (cuts[boundary] <= previous.timeMs) boundary++;
    if (cuts[boundary] <= current.timeMs) continue;
    if (previous.endMs === current.timeMs && previous.timeMs < current.timeMs &&
        current.timeMs - previous.timeMs <= MAX_LINK_MS) connect(runs, previous.timeMs, current.timeMs);
  }
  return runs;
}

/** Index adjacent checks of a single ID. Keep preview segments separate from evidence. */
function detectionRuns(samples, clock, segments) {
  const runs = [];
  let previous;
  for (const sample of samples) {
    const {timeMs} = sample;
    const check = clock.get(timeMs);
    if (previous && check && check.index === previous.index + 1 && check.shot === previous.shot &&
        check.source === previous.source && timeMs - previous.timeMs <= MAX_LINK_MS) {
      connect(runs, previous.timeMs, timeMs);
      if (!segments.has(previous.timeMs)) segments.set(previous.timeMs, []);
      segments.get(previous.timeMs).push([previous.sample, sample]);
    }
    previous = check && {...check, timeMs, sample};
  }
  return runs;
}

/** Collect UI shapes at exact timestamps, keeping proposed controls distinct from measured panels. */
function structureTrack(geometry, frames) {
  const key = "structure/ui", label = uiText("Каркас UI");
  const samples = new Map();
  /** Accept normalized frame boxes only. A label or recognized text alone has no geometry. */
  function collect(timeMs, rows, candidate = false) {
    if (!Number.isInteger(timeMs) || timeMs < 0 || !Array.isArray(rows)) return;
    for (const row of rows) {
      const box = row?.box;
      if (!validBox(box) || box[0] < 0 || box[1] < 0 || box[0]+box[2] > 1.001 || box[1]+box[3] > 1.001) continue;
      if (!samples.has(timeMs)) samples.set(timeMs, {kind: "interface", timeMs, label, trackKey: key,
        sampleId: key + "/" + timeMs, shapes: [], text: uiText("Пунктиром показаны возможные элементы интерфейса")});
      const shapes = samples.get(timeMs).shapes;
      if (shapes.length >= 64) break;
      shapes.push({box, candidate});
    }
  }
  const windows = geometry?.windows;
  for (const sample of geometry?.samples ?? []) {
    if (Array.isArray(windows) && !windows.some(window => window.status === "ok" &&
        window.startMs <= sample.timeMs && sample.timeMs < window.endMs)) continue;
    collect(sample.timeMs, sample.interfaceBlocks);
    collect(sample.timeMs, sample.uiHypotheses, true);
  }
  for (const frame of frames) {
    for (const panel of frame.interfaces ?? []) {
      if (["ui", "mobile-ui", "graphic-ui"].includes(panel.panelType)) collect(frame.timeMs, panel.elements);
    }
  }
  if (samples.size) return {key, label, kind: "interface", ink: "#74eedb", samples: [...samples.values()]};
}

/** Build source-time measurements without claiming that a detected box persisted between samples. */
export function observationIndex(data, contours = data?.faceMotion, pageCuts) {
  const tracks = new Map();
  const byTime = new Map();
  /** Validate and index each marker by source identity and frame time. */
  function add(key, kind, label, timeMs, box, extra = {}) {
    if (!validBox(box) || !Number.isInteger(timeMs) || timeMs < 0 || !label) return;
    if (!tracks.has(key)) {
      const ink = kind === "text" ? "#ffdb80" : kind === "face" ? "#c3c7ff" : inks[tracks.size % inks.length];
      tracks.set(key, {key, label, kind, ink, samples: []});
    }
    const track = tracks.get(key);
    const mark = {kind, label, timeMs, box, trackKey: key, ink: track.ink,
      sampleId: key + "/" + timeMs, ...extra};
    track.samples.push(mark);
    if (!byTime.has(timeMs)) byTime.set(timeMs, []);
    byTime.get(timeMs).push(mark);
  }
  const frames = visibleSceneFrames(data?.sceneEvidence);
  const structure = structureTrack(data?.frameGeometry, frames);
  if (structure) tracks.set(structure.key, structure);
  for (const clip of data?.objectTimeline ?? []) {
    if (["mobile-ui", "ui"].includes(clip.label) || !clip.id) continue;
    for (const [stamp, box] of clip.boxSamples ?? []) {
      add("object/" + clip.id, "object", clip.label, stamp, box, {trackId: clip.id});
    }
  }
  for (const frame of frames) {
    const repeats = new Map();
    for (const line of frame.text ?? []) {
      if (typeof line.text !== "string" || !line.text.trim()) continue;
      // A repeated string groups readings within a shot. It is not a physical object ID.
      const index = repeats.get(line.text) ?? 0;
      repeats.set(line.text, index + 1);
      const key = JSON.stringify(["ocr", frame.shot, line.text, index]);
      add(key, "text", line.text, frame.timeMs, line.box, {text: line.text});
    }
  }
  for (const frame of contours?.frames ?? []) {
    for (const face of frame.faces ?? []) {
      const id = face.trackId;
      if (id == null) continue;
      const info = [gazeLabel(face)];
      const gaze = estimatedGaze(face);
      for (const [name, value] of [[uiText("Голова"), face.metrics?.yawDeg], [uiText("Взгляд"), gaze?.yawDeg]]) {
        if (Number.isFinite(value)) info.push(name + " " + value.toFixed(1) + "°");
      }
      add("face/" + id, "face", String(id).toUpperCase(), frame.timeMs, face.box,
        {contourId: id, endMs: frame.endMs, text: info.join(" · ")});
    }
  }
  const cuts = pageCuts ?? shotBoundaries(data, frames);
  const clock = detectorClock(frames, cuts);
  const segments = new Map();
  for (const track of tracks.values()) {
    track.samples.sort((a,b) => a.timeMs - b.timeMs);
    if (track.kind === "object") track.runs = detectionRuns(track.samples, clock, segments);
    if (track.kind === "face") track.runs = contourRuns(track.samples, cuts);
  }
  const bridges = Array.from(segments, ([timeMs, pairs]) => ({timeMs, pairs})).sort((a,b) => a.timeMs-b.timeMs);
  return {tracks, byTime, structure, cuts, bridges};
}

/** Lower bound on the ordered, millisecond sample axis. */
export function firstSample(rows, stamp) {
  let lo = 0, hi = rows.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (rows[mid].timeMs < stamp) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** Face measurements apply to one decoded frame. Other points apply only at their exact timestamp. */
export function observationAt(track, stamp) {
  if (!track) return;
  const sample = track.samples[firstSample(track.samples, Math.round(stamp) + 1) - 1];
  if (sample && (sample.timeMs === Math.round(stamp) || stamp < sample.endMs)) return sample;
}

/** Rank nested marks by area, preferring OCR to the surrounding object. */
export function marksInside(marks, x, y) {
  return marks.filter(({box: [l,t,w,h]}) => x >= l && y >= t && x <= l+w && y <= t+h)
    .sort((a,b) => a.box[2]*a.box[3] - b.box[2]*b.box[3]);
}

/** Locate only visible samples with a one-hit-area margin. Dense points remain individually reachable. */
export function visibleGroups(samples, offset, width, lead, scale, hit = 24) {
  const start = (offset - lead - hit) / scale;
  const groups = [];
  for (let i = firstSample(samples, start); i < samples.length; i++) {
    const point = samples[i], x = lead + point.timeMs * scale;
    if (x > offset + width + hit) break;
    const last = groups.at(-1);
    if (last && x - last.x < hit) last.points.push(point);
    else groups.push({x, points: [point]});
  }
  return groups;
}
