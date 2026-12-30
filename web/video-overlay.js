import {uiText} from "./i18n.js";
import {effectiveSpeaker, mixedSpeakerLabel} from "./speaker-label.js";
import {packMedia} from "./person-layer.js";
import {paintFaceMotion} from "./face-motion-overlay.js";
import {timelineIntervalLookup} from "./timeline-intervals.js";
import {directionOf, gazeIcon, gazeTargetLabel} from "./speaker-gaze.js";
import {prepareRgbGrid, paintRgbGrid} from "./video-color-grid.js";
import {prepareTextureGrid, paintTextureGrid} from "./video-texture-grid.js";
import {uiComponentLabel} from "./video-ui-components.js";

import {marksInside} from "./editor-observations.js";
import {matchesSeekFrame, setSeekFrameLookup} from "./editor-playback-controls.js";
import {paintIsolated, paintMeasuredMarks, reviewFrame} from "./editor-marks.js";

export const FRAME_COLORS = Object.freeze({
  face: "#f5f1e8", speech: "#ffb34e", body: "#70dddb", object: "#99e198", text: "#c7adfb",
  interface: "#98bfff", change: "#ffdf66", graphic: "#ff9ddc",
});
const {face: FACE, speech: SPEAKING, body: BODY} = FRAME_COLORS;
const OBJECT_LIMIT = 3;
const DISPLAY_LABELS = new Set(["tv", "tv screen", "monitor", "screen"]);
const TEXT_LIMIT = 4;
const DEPTH_LABELS = {foreground: "Передний план", midground: "Средний план", background: "Задний план"};
const GAZE_LABELS = {left: "←", right: "→", center: "•"};
const VERTICAL_DIRECTIONS = {up: "↑", down: "↓"};
const SCENE_RADIUS_MS = 100;
const PANEL_RADIUS_MS = 750;
const CHANGE_PREVIEW_MS = 700;
const CHANGE_VERIFICATION_LIMIT_MS = 2400;
const intervalStart = row => row.startMs;
const isGraphic = region => region.basis === "overlay-persistence";

/** Resolve all rectangles covering the timestamp, including independently appearing graphics. */
function regionLookup(rows = []) {
  const at = timelineIntervalLookup(rows.map(row => [row.startMs, row.endMs, row.regions]));
  return stamp => at(stamp).flat();
}

/** Keep the same color in the browser and the serialized MP4 drawing instructions. */
function outlineColor(hex, alpha) {
  const value = Number.parseInt(hex.slice(1), 16);
  return `rgba(${value >> 16}, ${(value >> 8) & 255}, ${value & 255}, ${alpha})`;
}
const OBJECT_OUTLINE = outlineColor(FRAME_COLORS.object, ".50");
const TEXT_OUTLINE = outlineColor(FRAME_COLORS.text, ".48");

/** Index ordered disjoint intervals, preserving first-match behavior for imported data. */
function intervalLookup(rows = []) {
  let previousEnd = -Infinity;
  for (const row of rows) {
    if (!Number.isFinite(row.startMs) || !Number.isFinite(row.endMs)
        || row.startMs < previousEnd || row.endMs <= row.startMs) {
      return time => rows.find(item => item.startMs <= time && time < item.endMs);
    }
    previousEnd = row.endMs;
  }
  return time => {
    const row = rows[after(rows, time, intervalStart) - 1];
    return row && time < row.endMs ? row : undefined;
  };
}

/** Build overlay lookups once per report or export rather than once per painted frame. */
function frameLookups(evidence, phrases) {
  const tracks = new Map();
  for (const row of evidence?.editorTimeline?.personMotion ?? []) {
    if (!Object.hasOwn(DEPTH_LABELS, row?.depth)) continue;
    const key = `${row.track}:${row.faceId}`;
    if (!tracks.has(key)) tracks.set(key, []);
    tracks.get(key).push(row);
  }
  for (const [key, rows] of tracks) tracks.set(key, intervalLookup(rows));
  return {
    phraseAt: intervalLookup(phrases),
    simultaneousAt: intervalLookup(evidence?.simultaneousFaces ?? []),
    localSpeechAt: intervalLookup(evidence?.visibleSpeechIntervals ?? []),
    depthAt: (track, face, stamp) => tracks.get(`${track}:${face}`)?.(stamp),
    personCuts: (evidence?.editorTimeline?.shots ?? []).map(shot => shot.startMs).sort((a, b) => a - b),
  };
}

/** Find a unique, sustained speaking face near the current frame. */
function sustainedFace(timeline, index, track) {
  const window = timeline.frames.slice(Math.max(0, index - 2), index + 3);
  return window.length === 5 && window.every(frame => {
    const active = frame.filter(hit => hit[5] === 1);
    return active.length === 1 && active[0][0] === track;
  });
}

/** Resolve the final timeline label for the visible face, excluding unassigned faces. */
function faceSpeaker(evidence, hit) {
  const binding = evidence?.faceSpeakers?.[hit[6] ?? hit[0]];
  return binding?.basis === "visible-only" ? null : binding?.speaker ?? null;
}

/** A frame can highlight only the final cue speaker or explicitly timed overlap speakers. */
function speakersAt(phrase, timeMs) {
  if (!phrase) return [];
  if (mixedSpeakerLabel(phrase, timeMs)) {
    return (phrase.overlaps ?? []).filter(span => span.startMs <= timeMs && timeMs < span.endMs)
      .flatMap(span => span.speakers);
  }
  const speaker = effectiveSpeaker(phrase);
  return speaker === null ? [] : [speaker];
}

/** Map the playback clock to detector hits and keep ambiguous speech detached from faces. */
export function frameAnnotation(evidence, phrases, timeMs, lookups) {
  const timeline = evidence?.timeline;
  const index = timeline ? Math.floor(timeMs / timeline.stepMs) : -1;
  const faces = timeline?.frames?.[index] ?? [];
  const phrase = lookups ? lookups.phraseAt(timeMs)
    : phrases.find(row => row.startMs <= timeMs && timeMs < row.endMs);
  const observation = phrase && evidence?.phrases?.[phrase.startMs]?.activity;
  const activeFaces = faces.filter(face => face[5] === 1);
  const allowed = speakersAt(phrase, timeMs);
  const confirmed = activeFaces.filter(hit => allowed.includes(faceSpeaker(evidence, hit)));
  let speakerFace;
  if (activeFaces.length === 1 && confirmed.length && observation?.state === "visible-active"
      && activeFaces[0][0] === observation.track) {
    speakerFace = observation.track;
  }
  if (!speakerFace && phrase && !mixedSpeakerLabel(phrase, timeMs) && activeFaces.length === 1 && confirmed.length) {
    const track = activeFaces[0][0];
    if (sustainedFace(timeline, index, track)) speakerFace = track;
  }
  const local = lookups?.localSpeechAt
    ? lookups.localSpeechAt(timeMs)
    : evidence?.visibleSpeechIntervals?.find(row => row.startMs <= timeMs && timeMs < row.endMs);
  const single = activeFaces.length === 1 ? activeFaces[0] : null;
  const bound = single ? faceSpeaker(evidence, single) : null;
  const localActive = !speakerFace && phrase && !mixedSpeakerLabel(phrase, timeMs) && single
    && local?.basis === "light-asd-local" && local.cueStartMs === phrase.startMs
    && local.track === single[0] && local.faceId === (single[6] ?? single[0])
    && (bound === null || allowed.includes(bound));
  if (localActive) speakerFace = local.track;
  const simultaneous = lookups ? lookups.simultaneousAt(timeMs)
    : evidence?.simultaneousFaces?.find(span => span.startMs <= timeMs && timeMs < span.endMs);
  const speakingFaces = simultaneous && !localActive
    ? confirmed.filter(hit => simultaneous.tracks.includes(hit[0])).map(hit => hit[0])
    : (speakerFace ? [speakerFace] : []);
  return {faces, phrase, speakerFace, speakingFaces};
}

/** Use sampled geometry only while the exact corresponding face track is present. */
export function personMarks(layer, faces, at, cuts = []) {
  const tracks = new Map(faces.map(face => [face[0], face[6] ?? face[0]]));
  const output = new Map();
  const rows = layer?.frames ?? [];
  const cut = after(cuts, at, value => value);
  const start = Math.max(at - 300, cuts[cut - 1] ?? 0);
  const finish = Math.min(at + 300, (cuts[cut] ?? Infinity) - 1);
  const nearby = rows.slice(after(rows, start - 1, frameTime), after(rows, finish, frameTime))
    .sort((a, b) => Math.abs(at - a.timeMs) - Math.abs(at - b.timeMs));
  for (const row of nearby) {
    const distance = Math.abs(row.timeMs - at);
    for (const person of row.people) {
      if (!tracks.has(person.track) || (Number.isInteger(person.faceId) && tracks.get(person.track) !== person.faceId)) continue;
      const mark = output.get(person.track) ?? {};
      if (!mark.box && distance <= 150) mark.box = person.box;
      if (!mark.gaze && distance <= 300) mark.gaze = person.gaze;
      if (!mark.headPose && distance <= 250) mark.headPose = person.headPose;
      if (!mark.gazeTarget && distance <= 125) mark.gazeTarget = person.gazeTarget;
      output.set(person.track, mark);
    }
  }
  return output;
}

/** Position the intrinsic video within a player using centered object-fit: contain. */
function imageBounds(video, width, height) {
  const scale = Math.min(width / video.videoWidth, height / video.videoHeight);
  const imageWidth = video.videoWidth * scale;
  const imageHeight = video.videoHeight * scale;
  return [(width - imageWidth) / 2, (height - imageHeight) / 2, imageWidth, imageHeight];
}

/** Draw a measured transcript window with an ellipsis on exceptionally long lines. */
function captionLines(ctx, text, width) {
  const lines = [];
  let line = "";
  let cropped = false;
  for (const word of text.split(/\s+/)) {
    const joined = line ? line + " " + word : word;
    if (ctx.measureText(joined).width > width && line) {
      lines.push(line);
      if (lines.length === 3) {
        cropped = true;
        break;
      }
      line = word;
    } else {
      line = joined;
    }
  }
  if (!cropped && line) lines.push(line);
  return lines.map((value, index) => {
    if (ctx.measureText(value).width <= width && !(cropped && index === 2)) return value;
    const letters = Array.from(value);
    while (letters.length && ctx.measureText(letters.join("") + "…").width > width) letters.pop();
    return letters.join("") + "…";
  });
}

/** Replace an overlapping coarse rectangle with its measured outline without assuming shared track IDs. */
function coveredByContour(contours, x, y, w, h) {
  for (const {box: [left, top, width, height]} of contours) {
    const dx = Math.min(x + w, left + width) - Math.max(x, left);
    const dy = Math.min(y + h, top + height) - Math.max(y, top);
    if (dx > 0 && dy > 0 && dx * dy >= .5 * Math.min(w * h, width * height)) return true;
  }
  return false;
}

/** Draw face tracks and retain the label bounds for collision-free caption placement. */
function drawFaces(ctx, faces, bounds, speakingFaces, faceSpeakers, marks, contours) {
  const [left, top, width, height] = bounds;
  let anchor;
  const labels = [];
  ctx.font = "600 12px system-ui";
  for (const [track, x, y, w, h, , face = track] of faces) {
    const box = [left + x * width, top + y * height, w * width, h * height];
    const active = speakingFaces.includes(track);
    if (contours && coveredByContour(contours, x, y, w, h)) {
      if (active) anchor = box;
      continue;
    }
    const color = active ? SPEAKING : FACE;
    ctx.lineWidth = 4;
    ctx.strokeStyle = "rgba(10, 8, 6, .78)";
    ctx.strokeRect(...box);
    ctx.lineWidth = 2;
    ctx.strokeStyle = color;
    ctx.strokeRect(...box);

    const binding = faceSpeakers?.[face];
    let caption = binding?.speaker && binding.basis !== "visible-only"
      ? uiText`Спикер ${binding.speaker}` : uiText`Лицо ${face}`;
    if (active && (!binding?.speaker || binding.basis === "visible-only")) {
      caption += " · " + uiText("Говорит в кадре");
    }
    const mark = marks.get(track);
    if (mark?.depth) caption += " · " + uiText(DEPTH_LABELS[mark.depth])
      + (mark.depthBasis === "relative-face-scale" ? " ≈" : "");
    const gaze = mark && directionOf(mark);
    if (gaze) caption += " · " + uiText("Взгляд") + " " + gazeIcon(gaze);
    const target = gazeTargetLabel(mark?.gazeTarget);
    if (target) caption += " · ≈ " + target;
    if (mark?.headPose) {
      const head = GAZE_LABELS[mark.headPose.horizontal] ?? "";
      const tilt = VERTICAL_DIRECTIONS[mark.headPose.vertical] ?? "";
      if (head || tilt) caption += " · " + uiText("Голова") + " " + (head === "•" && tilt ? tilt : head + tilt);
    }
    ctx.font = "600 12px system-ui";
    const textWidth = ctx.measureText(caption).width;
    if (textWidth + 12 > width) {
      ctx.font = `600 ${Math.max(8, Math.floor(12 * (width - 12) / textWidth))}px system-ui`;
    }
    const size = Math.min(width, ctx.measureText(caption).width + 12);
    const labelX = Math.min(box[0], left + width - size);
    const labelY = Math.max(top, box[1] - 20);
    ctx.fillStyle = "rgba(16, 13, 10, .94)";
    const labelBounds = [labelX, labelY, size, 20];
    ctx.fillRect(...labelBounds);
    labels.push(labelBounds);
    ctx.fillStyle = color;
    ctx.fillText(caption, labelX + 6, labelY + 14);
    if (active) anchor = box;
  }
  return {anchor, labels};
}

/** Outline the visible body beneath the existing face layer. */
function drawBodies(ctx, marks, bounds) {
  const [left, top, width, height] = bounds;
  ctx.save();
  ctx.lineWidth = 2;
  ctx.strokeStyle = BODY;
  ctx.setLineDash([7, 4]);
  for (const {box} of marks.values()) {
    if (!box) continue;
    const [x, y, w, h] = box;
    ctx.strokeRect(left + x * width, top + y * height, w * width, h * height);
  }
  ctx.restore();
}

/** Keep the caption near an active face, or centered above the player controls. */
function drawCaption(ctx, phrase, anchor, width, height, label, labels) {
  const fontSize = width < 380 ? 13 : 15;
  const lineHeight = fontSize + 5;
  ctx.font = `600 ${fontSize}px system-ui`;
  const text = label ? `${label} · ${phrase.text}` : phrase.text;
  const lines = captionLines(ctx, text, Math.min(420, width - 40));
  const boxWidth = Math.max(...lines.map(line => ctx.measureText(line).width)) + 20;
  const boxHeight = lines.length * lineHeight + 12;
  const controlsHeight = width < 400 ? 72 : 56;
  const bottom = Math.max(8, height - controlsHeight - boxHeight);
  let left = (width - boxWidth) / 2;
  let top = bottom;
  if (anchor) {
    const [x, y, w, h] = anchor;
    left = Math.min(Math.max(8, x + (w - boxWidth) / 2), width - boxWidth - 8);
    const below = y + h + 9;
    top = below <= bottom ? below : Math.max(8, Math.min(bottom, y - 28 - boxHeight));
  }
  top = captionTop(left, top, boxWidth, boxHeight, height, bottom, labels);
  ctx.fillStyle = "rgba(16, 13, 10, .92)";
  ctx.fillRect(left, top, boxWidth, boxHeight);
  if (anchor) {
    ctx.fillStyle = SPEAKING;
    ctx.fillRect(left, top, 3, boxHeight);
  }
  ctx.fillStyle = FACE;
  lines.forEach((line, index) => ctx.fillText(line, left + 10, top + 6 + fontSize + index * lineHeight));
}

/** Move a caption clear of face labels, preferring the area above player controls. */
function captionTop(left, preferred, width, height, frameHeight, controlsLimit, labels) {
  const neighbors = labels.filter(([x, , w]) => x < left + width && left < x + w);
  const candidates = [preferred, ...neighbors.map(([, top, , h]) => top + h + 4)];
  for (const [, top] of neighbors) candidates.push(top - height - 4);
  const clear = top => neighbors.every(([, y, , h]) => top + height <= y || y + h <= top);
  for (const limit of [controlsLimit, frameHeight - height - 4]) {
    const position = candidates.find(top => top >= 4 && top <= limit && clear(top));
    if (position !== undefined) return position;
  }
  return preferred;
}

/** Draw OCR lines and object boxes on the single sampled frame selected by the user. */
function drawScene(ctx, frame, bounds) {
  const [left, top, width, height] = bounds;
  ctx.save();
  ctx.lineWidth = 2;
  ctx.setLineDash([5, 3]);
  ctx.strokeStyle = FRAME_COLORS.text;
  for (const {box: [x, y, w, h]} of frame.text) ctx.strokeRect(left + x * width, top + y * height, w * width, h * height);
  ctx.strokeStyle = FRAME_COLORS.object;
  for (const {box: [x, y, w, h]} of frame.objects) ctx.strokeRect(left + x * width, top + y * height, w * width, h * height);
  ctx.restore();
}

/** Return the first item strictly after a playback timestamp. */
function after(items, time, stamp) {
  let left = 0, right = items.length;
  while (left < right) {
    const middle = (left + right) >>> 1;
    if (stamp(items[middle]) <= time) left = middle + 1;
    else right = middle;
  }
  return left;
}

const frameTime = frame => frame.timeMs;

/** Use only the decoded half-open frame interval. No nearest-neighbour preview across gaps or cuts. */
export function faceMotionAt(report, timeMs) {
  if (!report || !Number.isFinite(timeMs) || timeMs >= report.endMs) return;
  const frame = report.frames[after(report.frames, timeMs, frameTime) - 1];
  if (frame && timeMs < frame.endMs) return frame;
}

/** Find the nearest measured people sample without blending observations across a cut. */
function personSampleAt(samples, cuts, time, visualCuts = []) {
  const index = after(samples, time, frameTime);
  const candidates = [samples[index - 1], samples[index]].filter(Boolean);
  const shot = after(cuts, time, value => value);
  const visualShot = after(visualCuts, time, value => value);
  return candidates
    .filter(row => Math.abs(row.timeMs - time) <= 500
      && after(cuts, row.timeMs, value => value) === shot
      && after(visualCuts, row.timeMs, value => value) === visualShot)
    .sort((a, b) => Math.abs(a.timeMs - time) - Math.abs(b.timeMs - time))[0];
}

/** Show a sampled person count only near its timestamp on the same shot. */
export function personCountAt(samples, cuts, time, visualCuts = []) {
  return personSampleAt(samples, cuts, time, visualCuts)?.count ?? null;
}

/** Prefer a measured object check, including a check with zero detections. */
export function sceneFrameAt(frames, cuts, time, radius = SCENE_RADIUS_MS) {
  const index = after(frames, time, frameTime);
  const previous = frames[index - 1], next = frames[index];
  const shot = after(cuts, time, value => value);
  const eligible = frame => frame && Math.abs(frame.timeMs - time) < radius &&
    after(cuts, frame.timeMs, value => value) === shot;
  if (eligible(previous) && (!eligible(next) || time - previous.timeMs <= next.timeMs - time)) return previous;
  return eligible(next) ? next : null;
}

const FRAME_ANALYSIS_RADIUS_MS = 750;
const EDGE_COLOR = "#f7dfad";
const PERSPECTIVE_COLOR = "#7cd9ff";
const RHYTHM_COLOR = "#f8a8db";
const INTERFACE_GEOMETRY_COLOR = "#8be7c4";
const MAX_MEASURED_EDGES = 120;
const MAX_DRAWN_EDGES = 36;
const MAX_PERSPECTIVE_RAYS = 3;
const EMPTY_EDGES = Object.freeze([]);
export const SURFACE_LABELS = Object.freeze({road: "Дорога", table: "Стол", window: "Окно", wall: "Стена", fence: "Ограда"});

/** Index measured samples, source cuts and covered windows once per report update. */
export function indexFrameAnalysis(layer) {
  const samples = Array.isArray(layer?.samples) ? layer.samples
    .filter(sample => Number.isFinite(sample?.timeMs) && sample.timeMs >= 0)
    .sort((a, b) => a.timeMs - b.timeMs) : [];
  const windows = Array.isArray(layer?.windows) ? layer.windows
    .filter(window => window?.status === "ok" && Number.isFinite(window.startMs) &&
      Number.isFinite(window.endMs) && window.endMs > window.startMs) : [];
  const cuts = Array.isArray(layer?.shotStartsMs) ? [...new Set([
    ...layer.shotStartsMs.filter(stamp => Number.isFinite(stamp) && stamp >= 0),
    ...windows.flatMap(window => [window.startMs, window.endMs]),
  ])].sort((a, b) => a - b) : null;
  return {samples, windows, cuts, bounded: Array.isArray(layer?.windows)};
}

/** A sampled mark can preview within its shot, with an exact-only fallback when cuts are unknown. */
export function frameAnalysisAt(layer, reportCuts, timeMs) {
  const window = layer.windows.find(row => row.startMs <= timeMs && timeMs < row.endMs);
  if (layer.bounded && !window) return null;
  const cutClock = layer.cuts ?? (reportCuts.length ? reportCuts : null);
  const sample = sceneFrameAt(layer.samples, cutClock ?? [], timeMs, cutClock ? FRAME_ANALYSIS_RADIUS_MS : 1);
  if (sample && window && (sample.timeMs < window.startMs || sample.timeMs >= window.endMs)) return null;
  return sample;
}

const imagePoint = ({x, y}) => Number.isFinite(x) && Number.isFinite(y) && x >= 0 && x <= 1 && y >= 0 && y <= 1;

/** Resolve a valid edge by its original report index without copying the measurement list. */
function measuredEdgeAt(edges, index) {
  if (index >= MAX_MEASURED_EDGES) return null;
  const edge = edges[index];
  if (!edge) return null;
  const {x1, y1, x2, y2} = edge;
  if (!Number.isFinite(x1) || !Number.isFinite(y1) || !Number.isFinite(x2) || !Number.isFinite(y2)) return null;
  return x1 >= 0 && x1 <= 1 && y1 >= 0 && y1 <= 1 && x2 >= 0 && x2 <= 1 && y2 >= 0 && y2 <= 1 ? edge : null;
}

/** Show the measured span of supporting edges and mark the separately inferred convergence. */
function drawPerspective(ctx, points, edges, width, height) {
  const familyColors = [PERSPECTIVE_COLOR, "#dbb7ff", "#ffbb8e", "#a9dfa0", "#f2df9a"];
  ctx.setLineDash([]);
  for (const [index, point] of points.slice(0, familyColors.length).entries()) {
    if (!point) continue;
    const parallel = point.kind === "parallel";
    if (!parallel && (!Number.isFinite(point.x) || !Number.isFinite(point.y)
        || Math.abs(point.x) > 64 || Math.abs(point.y) > 64)) continue;
    ctx.strokeStyle = ctx.fillStyle = familyColors[index];
    const x = point.x * width, y = point.y * height;
    let rays = 0;
    ctx.beginPath();
    if (Array.isArray(point.edgeIndices)) {
      for (const index of point.edgeIndices) {
        const edge = measuredEdgeAt(edges, index);
        if (!edge) continue;
        const x1 = edge.x1 * width, y1 = edge.y1 * height;
        const x2 = edge.x2 * width, y2 = edge.y2 * height;
        const dx = x2 - x1, dy = y2 - y1;
        const rx = x - (x1 + x2) / 2, ry = y - (y1 + y2) / 2;
        const length = Math.hypot(dx, dy) * Math.hypot(rx, ry);
        if (!parallel && (!length || Math.abs(dx * ry - dy * rx) / length > .12)) continue;
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        if (++rays === MAX_PERSPECTIVE_RAYS) break;
      }
    }
    if (rays) ctx.stroke();
    if (imagePoint(point)) ctx.fillRect(x - 2, y - 2, 4, 4);
  }
}

/** Trace a bounded polygon or a qualified continuation in source coordinates. */
function drawGeometryPath(ctx, points, width, height, closed, maxPoints = 8) {
  if (!Array.isArray(points) || points.length < 2 || points.length > maxPoints ||
      !points.every(point => Array.isArray(point) && point.length === 2 && imagePoint({x: point[0], y: point[1]}))) return;
  ctx.beginPath();
  ctx.moveTo(points[0][0] * width, points[0][1] * height);
  for (const [x, y] of points.slice(1)) ctx.lineTo(x * width, y * height);
  if (closed) ctx.closePath();
  ctx.stroke();
}

/** Draw a local direction centered on the interval that supports it. */
function drawMeasuredDirection(ctx, {points, angleDeg}, width, height) {
  if (points?.length !== 2 || !Number.isFinite(angleDeg)) return;
  const [[x, y], [u, v]] = points;
  const angle = angleDeg * Math.PI / 180;
  const halfLength = Math.min(30, Math.hypot((u - x) * width, (v - y) * height) / 2);
  const dx = Math.cos(angle) * halfLength / width;
  const dy = Math.sin(angle) * halfLength / height;
  const centerX = (x + u) / 2;
  const centerY = (y + v) / 2;
  drawGeometryPath(ctx, [[centerX - dx, centerY - dy], [centerX + dx, centerY + dy]], width, height, false);
}

/** Mark measured edge junctions using short arms instead of extending every edge across the frame. */
function drawCorners(ctx, corners, edges, width, height) {
  ctx.setLineDash([]);
  ctx.strokeStyle = PERSPECTIVE_COLOR;
  ctx.fillStyle = PERSPECTIVE_COLOR;
  const measured = corners.filter(corner => corner && imagePoint(corner) && Array.isArray(corner.edgeIndices));
  const strongest = measured.slice(0, 4);
  // Keep a supported foreground junction visible when the far wall contributes more candidates.
  const foreground = measured.find(corner => corner.y >= .55 && corner.y < .94);
  for (const corner of new Set(foreground ? [...strongest, foreground] : strongest)) {
    const x = corner.x * width, y = corner.y * height;
    ctx.beginPath();
    for (const index of corner.edgeIndices.slice(0, 2)) {
      const edge = measuredEdgeAt(edges, index);
      if (!edge) continue;
      const a = [edge.x1 * width - x, edge.y1 * height - y];
      const b = [edge.x2 * width - x, edge.y2 * height - y];
      const delta = Math.hypot(...a) > Math.hypot(...b) ? a : b;
      const length = Math.hypot(...delta);
      if (length < 2) continue;
      const fraction = Math.min(1, Math.max(14, Math.min(width, height) * .048) / length);
      ctx.moveTo(x, y);
      ctx.lineTo(x + delta[0] * fraction, y + delta[1] * fraction);
    }
    ctx.stroke();
    ctx.fillRect(x - 2, y - 2, 4, 4);
  }
}

/** Draw a small selection of measured interface boxes without assigning UI behavior. */
function drawInterfaceBlocks(ctx, blocks, width, height) {
  ctx.strokeStyle = INTERFACE_GEOMETRY_COLOR;
  ctx.setLineDash([3, 3]);
  const grid = [];
  const layout = [];
  for (const block of blocks.slice(0, 16)) {
    const box = block?.box;
    if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite)) continue;
    const [x, y, w, h] = box;
    if (w <= 0 || h <= 0 || !imagePoint({x, y}) || !imagePoint({x: x + w, y: y + h})) continue;
    (block.kind === "grid-cell" ? grid : layout).push(box);
  }
  ctx.beginPath();
  for (const [x, y, w, h] of [...layout.slice(0, 5), ...grid.slice(0, 6)]) {
    ctx.rect(x * width, y * height, w * width, h * height);
  }
  ctx.stroke();
}

const REFINED_KIND = {head: ["Голова", "face"], person: ["Фигура", "body"],
  object: ["Предмет", "object"], text: ["Текст", "text"]};

/** Resolve only verified intervals. An unverified gap must stay blank. */
export function refinedTracksAt(tracks, stamp) {
  const visible = [];
  for (const track of tracks) {
    if (!Object.hasOwn(REFINED_KIND, track.kind) || stamp < track.visibleFromMs || stamp >= track.firstObservedMs) continue;
    const sample = track.samples.find(row => row.timeMs <= stamp && stamp < row.endMs);
    if (!sample) continue;
    const speech = track.earlySpeech;
    const speaking = track.kind === "head" && speech?.basis === "light-asd-early-recheck"
      && speech.startMs <= stamp && stamp < speech.endMs;
    visible.push({...track, sample, ...(speaking ? {speaking} : {})});
  }
  return visible;
}

/** Mark early, image-supported positions separately from raw detector results. */
function drawRefinedTracks(ctx, tracks, width, height) {
  if (!tracks.length) return;
  ctx.save();
  ctx.setLineDash([5, 4]);
  ctx.lineWidth = 1.5;
  ctx.font = "600 12px system-ui";
  for (const {kind, label, sample, speaking} of tracks) {
    if (!Array.isArray(sample.box) || sample.box.length !== 4 || !sample.box.every(Number.isFinite)) continue;
    const [x, y, w, h] = sample.box;
    const [name, palette] = REFINED_KIND[kind];
    const caption = (kind === "object" || kind === "text" ? label : uiText(name))?.slice(0, 42) || uiText(name);
    const copy = speaking ? uiText("Ранняя речь · лицо {0}", label)
      : uiText("Раннее наблюдение") + " · " + caption;
    const size = Math.min(width, ctx.measureText(copy).width + 8);
    const left = Math.max(0, Math.min(x * width, width - size));
    const top = Math.max(0, y * height - 18);
    ctx.strokeStyle = FRAME_COLORS[palette];
    ctx.strokeRect(x * width, y * height, w * width, h * height);
    ctx.fillStyle = "rgba(16, 13, 10, .94)";
    ctx.fillRect(left, top, size, 18);
    ctx.fillStyle = FRAME_COLORS[palette];
    ctx.fillText(copy, left + 4, top + 13, Math.max(0, size - 8));
  }
  ctx.restore();
}

/** Keep playback marks to the measured patch centers. */
function drawRhythms(ctx, rhythms, width, height) {
  ctx.fillStyle = RHYTHM_COLOR;
  for (const pattern of rhythms.slice(0, 4)) {
    for (const point of rhythmPoints(pattern)) ctx.fillRect(point.x * width - 2, point.y * height - 2, 4, 4);
  }
}

/** Read only the finite patch centers used by playback and frame inspection. */
function rhythmPoints(pattern) {
  const points = Array.isArray(pattern?.points)
    ? pattern.points.slice(0, 18).filter(point => point && imagePoint(point)) : [];
  return points.length >= 3 ? points : [];
}

/** On the paused inspection frame, show what each numbered rhythm matched. */
export function paintRhythmDetails(ctx, rhythms, width, height) {
  ctx.save();
  ctx.strokeStyle = ctx.fillStyle = RHYTHM_COLOR;
  ctx.lineWidth = 1.5;
  ctx.font = "600 12px system-ui";
  const labels = [];
  for (const [index, pattern] of rhythms.slice(0, 4).entries()) {
    const points = rhythmPoints(pattern);
    if (!points.length) continue;
    const boxes = Array.isArray(pattern.motifBoxes) ? pattern.motifBoxes.slice(0, 18)
      .filter(box => Array.isArray(box) && box.length === 4 && box.every(Number.isFinite)) : [];
    for (const [x, y, w, h] of boxes) ctx.strokeRect(x * width, y * height, w * width, h * height);
    const x = Math.max(2, Math.min(width - 27, points[0].x * width + 5));
    const start = Math.max(13, points[0].y * height - 7);
    const y = [start, start + 15, start - 15, start + 30, start - 30].find(top =>
      top >= 13 && top <= height - 3 && !labels.some(([a, b]) => Math.abs(a - x) < 27 && Math.abs(b - top) < 15));
    if (y === undefined) continue;
    labels.push([x, y]);
    ctx.fillStyle = "#141318";
    ctx.fillRect(x - 2, y - 11, 25, 14);
    ctx.fillStyle = RHYTHM_COLOR;
    ctx.fillText("#" + (index + 1), x, y);
  }
  ctx.restore();
}

/** Draw compensated movement vectors and one supported horizon, when available. */
function drawSceneMotion(ctx, motion, edges, width, height) {
  ctx.strokeStyle = ctx.fillStyle = FRAME_COLORS.object;
  const valid = motion.slice(0, 3).filter(row => [row?.from, row?.to].every(point =>
    Array.isArray(point) && point.length === 2 && imagePoint({x: point[0], y: point[1]})));
  const reference = valid.find(row => row.edgeIndices?.length);
  const horizon = reference?.horizon;
  if (reference) {
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    for (const index of reference.edgeIndices.slice(0, 2)) {
      const edge = measuredEdgeAt(edges, index);
      if (edge) {
        ctx.moveTo(edge.x1 * width, edge.y1 * height);
        ctx.lineTo(edge.x2 * width, edge.y2 * height);
      }
    }
    ctx.stroke();
  }
  if (Array.isArray(horizon) && horizon.length === 2 && horizon.every(point =>
    Array.isArray(point) && point.length === 2 && point.every(Number.isFinite))) {
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(horizon[0][0] * width, horizon[0][1] * height);
    ctx.lineTo(horizon[1][0] * width, horizon[1][1] * height);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  for (const row of valid) {
    const [x, y] = [row.to[0] * width, row.to[1] * height];
    const [a, b] = [row.from[0] * width, row.from[1] * height];
    const angle = Math.atan2(y - b, x - a);
    const arm = Math.min(9, Math.hypot(x - a, y - b) * .6);
    ctx.beginPath();
    ctx.moveTo(a, b);
    ctx.lineTo(x, y);
    for (const turn of [-.55, .55]) {
      ctx.moveTo(x, y);
      ctx.lineTo(x - arm * Math.cos(angle + turn), y - arm * Math.sin(angle + turn));
    }
    ctx.stroke();
  }
}

/** Paint each opt-in overlay independently within the decoded image bounds. */
export function paintFrameAnalysis(ctx, width, height, geometry, rhythm, toggles) {
  if ((!geometry || (!toggles.edges && !toggles.perspective)) && (!rhythm || !toggles.rhythm)) return;
  const edges = Array.isArray(geometry?.edges) ? geometry.edges : EMPTY_EDGES;
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, width, height);
  ctx.clip();
  ctx.lineWidth = 1.5;
  ctx.shadowColor = "#141318";
  ctx.shadowBlur = 2;
  if (toggles.edges && edges.length) {
    ctx.strokeStyle = EDGE_COLOR;
    ctx.beginPath();
    const limit = Math.min(edges.length, MAX_MEASURED_EDGES);
    let drawn = 0;
    for (let index = 0; index < limit; index++) {
      const edge = measuredEdgeAt(edges, index);
      if (!edge) continue;
      ctx.moveTo(edge.x1 * width, edge.y1 * height);
      ctx.lineTo(edge.x2 * width, edge.y2 * height);
      if (++drawn === MAX_DRAWN_EDGES) break;
    }
    ctx.stroke();
  }
  if (toggles.edges && geometry?.interfaceBlocks?.length) {
    drawInterfaceBlocks(ctx, geometry.interfaceBlocks, width, height);
  }
  if (toggles.edges && Array.isArray(geometry?.surfaces)) {
    ctx.strokeStyle = FRAME_COLORS.object;
    ctx.setLineDash([2, 4]);
    for (const surface of geometry.surfaces.slice(0, 5)) {
      if (Object.hasOwn(SURFACE_LABELS, surface?.kind)) {
        drawGeometryPath(ctx, surface.polygon, width, height, true, surface.kind === "fence" ? 32 : 8);
      }
    }
  }
  if (toggles.perspective) {
    if (Array.isArray(geometry?.landscape?.skyline)) {
      ctx.strokeStyle = "#a9dfa0";
      ctx.setLineDash([]);
      for (const segment of geometry.landscape.skyline.slice(0, 8)) {
        drawGeometryPath(ctx, segment, width, height, false);
      }
    }
    if (Array.isArray(geometry?.roadBoundaries)) {
      ctx.strokeStyle = FRAME_COLORS.object;
      for (const boundary of geometry.roadBoundaries.slice(0, 2)) {
        ctx.setLineDash(boundary.basis === "same-shot-lane-transfer" ? [5, 4] : []);
        drawGeometryPath(ctx, boundary.points, width, height, false, 2);
      }
      ctx.setLineDash([]);
    }
    const families = geometry?.perspectiveFamilies ?? geometry?.vanishingPoints;
    if (Array.isArray(families)) drawPerspective(ctx, families, edges, width, height);
    if (Array.isArray(geometry?.corners)) drawCorners(ctx, geometry.corners, edges, width, height);
    if (Array.isArray(geometry?.objectMotion)) drawSceneMotion(ctx, geometry.objectMotion, edges, width, height);
    if (Array.isArray(geometry?.surfaces)) {
      ctx.strokeStyle = PERSPECTIVE_COLOR;
      for (const surface of geometry.surfaces.slice(0, 5).filter(Boolean)) {
        if (surface.textureDirections?.length) {
          ctx.setLineDash([2, 3]);
          for (const section of surface.textureDirections.slice(0, 4)) {
            drawMeasuredDirection(ctx, section, width, height);
          }
        } else if (surface.axis) {
          ctx.setLineDash([5, 4]);
          if (Number.isFinite(surface.confirmation?.angleDeg)) {
            drawMeasuredDirection(ctx, {points: surface.axis, angleDeg: surface.confirmation.angleDeg}, width, height);
          } else {
            drawGeometryPath(ctx, surface.axis, width, height, false);
          }
        }
      }
      ctx.setLineDash([]);
    }
  }
  if ((toggles.edges || toggles.perspective) && Array.isArray(geometry?.guideLinks)) {
    ctx.strokeStyle = PERSPECTIVE_COLOR;
    ctx.setLineDash([3, 3]);
    for (const link of geometry.guideLinks.slice(0, 12)) {
      if (link.points?.length === 2) drawGeometryPath(ctx, link.points, width, height, false);
    }
    ctx.setLineDash([]);
  }
  if (toggles.rhythm && Array.isArray(rhythm?.rhythms)) {
    drawRhythms(ctx, rhythm.rhythms, width, height);
  }
  ctx.restore();
}

const sampleTime = ([time]) => time;

/** Index canonical track boxes once. Legacy reports without measurements use raw frames. */
function indexObjectTracks(clips) {
  if (!Array.isArray(clips) || clips.some(clip => !Array.isArray(clip.boxSamples) || !clip.boxSamples.length)) {
    return null;
  }
  const rows = [];
  for (const clip of clips) {
    // The independently measured panel has its own outline.
    if (clip.label === "mobile-ui" || clip.label === "ui") continue;
    const isolated = clip.boxSamples.length === 1;
    rows.push({clip, isolated, startMs: clip.startMs - (isolated ? SCENE_RADIUS_MS : 0),
      endMs: clip.endMs + (isolated ? SCENE_RADIUS_MS : 0)});
  }
  rows.sort((a, b) => a.startMs - b.startMs);
  const edges = new Set();
  const endThrough = [];
  let latestEnd = -Infinity;
  for (const {startMs, endMs, clip: {boxSamples}} of rows) {
    edges.add(startMs).add(endMs);
    for (const [stamp] of boxSamples) edges.add(stamp);
    latestEnd = Math.max(latestEnd, endMs);
    endThrough.push(latestEnd);
  }
  return {rows, endThrough, edges};
}

/** Hold the last measured box until the next sample within the same shot-local track. */
function objectMarksAt(tracks, cuts, timeMs, nearbyFrame) {
  const {rows, endThrough} = tracks;
  const marks = [];
  const cutIndex = after(cuts, timeMs, value => value);
  const shotStart = cuts[cutIndex - 1] ?? -Infinity;
  const first = after(endThrough, timeMs, value => value);
  const limit = after(rows, timeMs, intervalStart);
  for (let index = first; index < limit; index++) {
    const {clip, isolated, endMs} = rows[index];
    if (timeMs >= endMs) continue;
    // A single detection needs the existing nearest-frame check to be visible at playback FPS.
    const sample = isolated ? clip.boxSamples[0] : clip.boxSamples[after(clip.boxSamples, timeMs, sampleTime) - 1];
    if (isolated && sample[0] !== nearbyFrame?.timeMs) continue;
    if (!sample || sample[0] < shotStart) continue;
    marks.push({label: clip.label, box: sample[1], score: sample[2], trackId: clip.id, timeMs: sample[0]});
  }
  return marks;
}

/** Check whether the measured panel covers the requested fraction of an object's box. */
function coveredByPanel([x, y, w, h], panels, fraction) {
  return panels.some(({box: [a, b, u, v]}) => {
    const commonWidth = Math.max(0, Math.min(x + w, a + u) - Math.max(x, a));
    const commonHeight = Math.max(0, Math.min(y + h, b + v) - Math.max(y, b));
    return commonWidth * commonHeight >= fraction * w * h;
  });
}

/** Suppress small contained marks in automatic preview and keep larger details first. */
function prominentMarks(rows, panels, limit) {
  if (!rows) return undefined;
  const area = ({box: [, , width, height]}) => width * height;
  return rows.filter(({box}) => !coveredByPanel(box, panels, .85))
    .sort((a, b) => area(b) - area(a) || (b.score ?? 0) - (a.score ?? 0)).slice(0, limit);
}

/** Draw the verified panel over its original source area in both preview and export. */
function drawPanels(ctx, panels, width, height) {
  if (!panels.length) return;
  ctx.save();
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = outlineColor(FRAME_COLORS.interface, ".85");
  for (const {box: [x, y, w, h]} of panels) {
    const left = Math.max(1, x * width), top = Math.max(1, y * height);
    ctx.strokeRect(left, top, Math.min(width - 1, (x + w) * width) - left,
                   Math.min(height - 1, (y + h) * height) - top);
  }
  ctx.restore();
}

/** Draw native components, keeping the letters and the icons readable below their outlines. */
function drawGraphicComponents(ctx, panel, width, height) {
  if (!panel?.elements?.length) return;
  const colors = {repeated_tile: "#ffc3df", tile_label: "#ffdd89", pictogram: "#81e5c0",
    avatar: "#8aceff", avatar_caption: "#e0c5ff"};
  ctx.save();
  ctx.lineWidth = 1.2;
  for (const item of panel.elements) {
    const color = colors[item.role];
    if (!color || !Array.isArray(item.box)) continue;
    const [x, y, w, h] = item.box;
    ctx.strokeStyle = color;
    ctx.strokeRect(x * width, y * height, w * width, h * height);
  }
  ctx.restore();
}

/** Never preview UI details from an upcoming frame or carry them across a cut. */
function graphicPanelAt(frames, cuts, stamp, selected) {
  if (selected && selected.timeMs <= stamp) {
    const panel = selected.interfaces?.find(row => row.panelType === "graphic-ui");
    return panel && {...panel, timeMs: selected.timeMs};
  }
  const shot = after(cuts, stamp, value => value);
  const index = after(frames, stamp, frameTime) - 1;
  for (let i = index; i >= 0; i--) {
    const frame = frames[i];
    if (stamp - frame.timeMs > PANEL_RADIUS_MS || shot !== after(cuts, frame.timeMs, value => value)) break;
    const panel = frame.interfaces?.find(row => row.panelType === "graphic-ui");
    if (panel) return {...panel, timeMs: frame.timeMs};
  }
  return undefined;
}

/** Draw quiet outlines at measured positions, with speech and faces layered above them. */
function drawObjects(ctx, objects, width, height) {
  if (!objects?.length) return;
  ctx.save();
  ctx.lineWidth = 1.25;
  ctx.strokeStyle = OBJECT_OUTLINE;
  for (const {box: [x, y, w, h]} of objects) {
    ctx.strokeRect(x * width, y * height, w * width, h * height);
  }
  ctx.restore();
}

/** Mark OCR regions near their measured frame without covering the lettering. */
function drawTextRegions(ctx, text, width, height) {
  if (!text?.length) return;
  ctx.save();
  ctx.lineWidth = 1.25;
  ctx.strokeStyle = TEXT_OUTLINE;
  ctx.setLineDash([5, 3]);
  for (const {box: [x, y, w, h]} of text) {
    ctx.strokeRect(x * width, y * height, w * width, h * height);
  }
  ctx.restore();
}

/** Draw measured changes or sustained graphic candidates as a separate technical layer. */
function drawChanges(ctx, changes, width, height, style) {
  if (!changes?.length) return;
  ctx.save();
  ctx.lineWidth = style === "graphic" ? 2 : 1.5;
  ctx.strokeStyle = FRAME_COLORS[style];
  ctx.setLineDash(style === "graphic" ? [7, 4] : [3, 3]);
  for (const {box: [x, y, w, h], recognition} of changes) {
    ctx.strokeRect(x * width, y * height, w * width, h * height);
    const label = recognition?.text?.[0]?.text ?? recognition?.objects?.[0]?.label;
    if (typeof label === "string" && label.trim()) {
      const caption = label.slice(0, 28);
      ctx.font = "600 12px system-ui";
      const size = Math.min(width, ctx.measureText(caption).width + 8);
      const left = Math.min(x * width, width - size);
      const top = Math.max(0, y * height - 18);
      ctx.fillStyle = "rgba(16, 13, 10, .94)";
      ctx.fillRect(left, top, size, 18);
      ctx.fillStyle = FRAME_COLORS[style];
      ctx.fillText(caption, left + 4, top + 13);
    }
  }
  ctx.restore();
}

/** Show matching inspected crops only up to their last visual check and within their shot. */
export function previewChangeRegions(exact, inspected, cuts, time) {
  const boundary = cuts[after(cuts, time, value => value) - 1] ?? 0;
  const visible = [];
  const overlaps = ({box}) => coveredByPanel(box, visible, .65)
    || visible.some(region => coveredByPanel(region.box, [{box}], .65));
  for (let index = after(inspected, time, intervalStart) - 1; index >= 0; index--) {
    const row = inspected[index];
    if (row.startMs < boundary || time - row.startMs > CHANGE_VERIFICATION_LIMIT_MS) break;
    if (time > (row.endMs ?? row.startMs + CHANGE_PREVIEW_MS)) continue;
    for (const region of row.regions) {
      if (!overlaps(region)) visible.push(region);
      if (visible.length >= 4) return visible;
    }
  }
  for (const region of exact ?? []) {
    if (!overlaps(region)) visible.push(region);
    if (visible.length >= 4) break;
  }
  return visible;
}

/** Resolve the one-based shot number in both the full monitor and an isolated selection. */
function shotAtTime(cuts, timeMs) {
  if (!cuts.length) return null;
  const count = after(cuts, timeMs, value => value);
  return Math.max(1, cuts[0] > 0 ? count + 1 : count);
}

/** Share the MP4 layout with the monitor. Only live and frozen previews pass face contours. */
export function paintTechnicalFrame(ctx, evidence, phrases, sceneFrames, cuts, timeMs, width, height,
                                    selected, textFrames = [], lookups, onFrame, panelFrames = [], objectTracks = null,
                                    changes = [], faceMotion, review) {
  const bounds = [0, 0, width, height];
  const {faces, phrase, speakerFace, speakingFaces} = frameAnnotation(evidence, phrases, timeMs, lookups);
  const overlap = phrase && (mixedSpeakerLabel(phrase, timeMs) ||
    (speakingFaces.length > 1 && !phrase.speakerNumber ? uiText("Голоса пересекаются") : null));
  const nearbyFrame = selected ?? sceneFrameAt(sceneFrames, cuts, timeMs);
  const objectMarks = selected || !objectTracks ? nearbyFrame?.objects
    : objectMarksAt(objectTracks, cuts, timeMs, nearbyFrame);
  const textFrame = selected ?? sceneFrameAt(textFrames, cuts, timeMs);
  const panelFrame = selected?.panelChecked ? selected : sceneFrameAt(panelFrames, cuts, timeMs, PANEL_RADIUS_MS);
  const panels = panelFrame?.interfaces?.filter(panel => panel?.panelType === "mobile-ui" || panel?.panelType === "ui") ?? [];
  const graphicPanel = graphicPanelAt(panelFrames, cuts, timeMs, selected);
  let objects = selected
    ? objectMarks.filter(item => !DISPLAY_LABELS.has(item.label) || !coveredByPanel(item.box, panels, .9))
    : prominentMarks(objectMarks, panels, OBJECT_LIMIT);
  let text = selected ? textFrame.text : prominentMarks(textFrame?.text, panels, TEXT_LIMIT);
  if (review?.points) {
    objects = review.points.filter(point => point.kind === "object");
    text = review.points.filter(point => point.kind === "text");
    // Keep legacy detections that do not provide sample tracks, only on their measured frame.
    if (!objectTracks && nearbyFrame?.timeMs === Math.round(timeMs) && !review.solo) {
      objects = nearbyFrame.objects ?? [];
      drawObjects(ctx, objects, width, height);
    }
  } else if (selected) drawScene(ctx, {...selected, objects}, bounds);
  else {
    drawObjects(ctx, objects, width, height);
    drawTextRegions(ctx, text, width, height);
  }
  const graphics = changes.filter(isGraphic);
  const frameChanges = changes.filter(region => !isGraphic(region));
  drawChanges(ctx, frameChanges, width, height, "change");
  drawChanges(ctx, graphics, width, height, "graphic");
  drawPanels(ctx, panels, width, height);
  drawGraphicComponents(ctx, graphicPanel, width, height);
  const marks = personMarks(evidence?.personLayer, faces, timeMs, cuts);
  for (const hit of faces) {
    const track = hit[0], face = hit[6] ?? track;
    const depth = lookups?.depthAt?.(track, face, timeMs) ?? (!lookups
      ? evidence?.editorTimeline?.personMotion?.find(row => row?.track === track && row.faceId === face
        && row.startMs <= timeMs && timeMs < row.endMs && Object.hasOwn(DEPTH_LABELS, row.depth))
      : undefined);
    if (depth) marks.set(track, {...marks.get(track), depth: depth.depth, depthBasis: depth.depthBasis});
  }
  drawBodies(ctx, marks, bounds);
  const {anchor, labels} = drawFaces(ctx, faces, bounds, speakingFaces, evidence?.faceSpeakers, marks, faceMotion?.faces);
  if (faceMotion?.faces.length) paintFaceMotion(ctx, faceMotion, width, height);
  const anchored = !overlap && speakingFaces.includes(speakerFace) ? anchor : null;
  const speaker = phrase && effectiveSpeaker(phrase);
  const speechLabel = overlap ?? (speaker ? uiText`Спикер ${speaker}` : null);
  if (phrase) drawCaption(ctx, phrase, anchored, width, height, speechLabel, labels);
  const suppressed = review?.points ? paintMeasuredMarks(ctx, review, width, height, faces, phrase) : 0;
  const personSample = onFrame && personSampleAt(evidence?.editorTimeline?.personPilot?.samples ?? [],
    cuts, timeMs, lookups?.personCuts);
  onFrame?.({
    timeMs, faces, marks, speakingFaces, phrase, speechLabel, faceMotion,
    observations: review?.points, suppressed,
    personCount: personSample?.count ?? null, personSample,
    shot: shotAtTime(cuts, timeMs),
    objects, text, panels: graphicPanel ? [...panels, graphicPanel] : panels, changes: frameChanges, graphics,
    panelTimeMs: panelFrame?.timeMs, objectTimeMs: nearbyFrame?.timeMs,
    depthPairs: nearbyFrame?.depthPairs,
  });
}

/** Keep drawing data declarative. Browser text measurement also sets the export positions. */
function recordDrawing(measure, target) {
  const states = [];
  const round = values => values.map(value => Math.round(value * 10) / 10);
  return {
    font: "600 12px system-ui", fillStyle: FACE, strokeStyle: FACE, lineWidth: 1, dash: [],
    save() {
      states.push({font: this.font, fillStyle: this.fillStyle, strokeStyle: this.strokeStyle,
        lineWidth: this.lineWidth, dash: this.dash});
    },
    restore() { Object.assign(this, states.pop()); },
    setLineDash(dash) { this.dash = dash; },
    measureText(text) {
      measure.font = this.font;
      return measure.measureText(text);
    },
    fillRect(...rect) { target.push(["fill", this.fillStyle, ...round(rect)]); },
    strokeRect(...rect) { target.push(["stroke", this.strokeStyle, ...round(rect), this.lineWidth, this.dash]); },
    fillText(text, x, y) {
      const size = Number(/(\d+)px/.exec(this.font)[1]);
      target.push(["text", this.fillStyle, ...round([x, y]), size, text]);
    },
  };
}

/** Build sparse timed vectors and coalesce identical adjacent painted samples. */
export function previewExportPlan(measure, evidence, phrases, sceneFrames, cuts, width, height, durationMs, textFrames = [], panelFrames = [], objectClips, changes = []) {
  const boundaries = new Set([0, durationMs]);
  const objectTracks = indexObjectTracks(objectClips);
  const changesAt = regionLookup(changes);
  for (const row of changes) {
    for (const edge of [row.startMs, row.endMs]) {
      if (0 < edge && edge < durationMs) boundaries.add(edge);
    }
  }
  for (const edge of objectTracks?.edges ?? []) {
    if (0 < edge && edge < durationMs) boundaries.add(edge);
  }
  const visual = evidence?.timeline;
  const visualEnd = Math.min(durationMs, (visual?.frames?.length ?? 0) * (visual?.stepMs ?? 40));
  const step = visual?.stepMs >= 20 ? visual.stepMs : 40;
  for (let at = 0; at <= visualEnd; at += step) boundaries.add(at);
  for (const boundary of cuts) {
    if (0 < boundary && boundary < durationMs) boundaries.add(boundary);
  }
  for (const row of evidence?.editorTimeline?.personMotion ?? []) {
    if (!Object.hasOwn(DEPTH_LABELS, row?.depth)) continue;
    for (const edge of [row.startMs, row.endMs]) {
      if (Number.isInteger(edge) && 0 < edge && edge < durationMs) boundaries.add(edge);
    }
  }
  for (const [frames, radius] of [[sceneFrames, SCENE_RADIUS_MS], [textFrames, SCENE_RADIUS_MS],
                                  [panelFrames, PANEL_RADIUS_MS]]) {
    for (const [index, frame] of frames.entries()) {
      const stamp = frame.timeMs;
      const next = frames[index + 1];
      const edges = [stamp - radius + 1, stamp + radius];
      if (next) edges.push(Math.floor((stamp + next.timeMs) / 2) + 1);
      for (const edge of edges) if (0 < edge && edge < durationMs) boundaries.add(edge);
    }
  }
  for (const cue of phrases) {
    for (const row of [cue, ...(cue.overlaps ?? [])]) {
      if (row.startMs > 0 && row.startMs < durationMs) boundaries.add(row.startMs);
      if (row.endMs > 0 && row.endMs < durationMs) boundaries.add(row.endMs);
    }
  }
  const times = [...boundaries].sort((a, b) => a - b);
  const lookups = frameLookups(evidence, phrases);
  const samples = [];
  let lastKey;
  for (let index = 0; index + 1 < times.length; index++) {
    const start = times[index], end = times[index + 1];
    const commands = [];
    paintTechnicalFrame(recordDrawing(measure, commands), evidence, phrases, sceneFrames, cuts, start, width, height,
                        null, textFrames, lookups, undefined, panelFrames, objectTracks, changesAt(start));
    const key = JSON.stringify(commands);
    const previous = samples.at(-1);
    if (commands.length && previous && previous[1] === start && lastKey === key) previous[1] = end;
    else if (commands.length) samples.push([start, end, commands]);
    lastKey = key;
  }
  return {format: "preview-v1", width, height, samples};
}

/** Resolve overlapping visual marks to the smallest measured rectangle at the clicked point. */
export function frameMarkAt(frame, x, y) {
  const candidates = [];
  for (const hit of frame.faces ?? []) {
    const [trackId, left, top, width, height, , faceId = trackId] = hit;
    candidates.push({kind: "face", faceId, trackId, label: uiText`Лицо ${faceId}`,
      box: [left, top, width, height], key: "faces", row: hit});
  }
  for (const [trackId, body] of frame.marks ?? []) {
    candidates.push({kind: "body", trackId, label: uiText`Трек ${trackId}`, box: body.box, key: "marks", row: body});
  }
  const layers = {objects: "object", panels: "interface", changes: "change", graphics: "graphic", text: "text"};
  for (const [key, kind] of Object.entries(layers)) {
    for (const row of frame[key] ?? []) {
      if (row.panelType === "graphic-ui") {
        for (const element of row.elements ?? []) {
          const label = uiComponentLabel(element);
          candidates.push({kind, label, text: element.text, box: element.box, key,
            row: {...element, label, timeMs: row.timeMs}});
        }
        continue;
      }
      const text = row.text ?? row.recognition?.text?.[0]?.text;
      candidates.push({kind, trackId: row.trackId, label: uiText(row.panelType ?? row.label ?? ""),
        text, box: row.box, key, row});
    }
  }
  let picked;
  let area = Infinity;
  for (const candidate of candidates) {
    if (!candidate.box) continue;
    const [left, top, width, height] = candidate.box;
    if (width <= 0 || height <= 0 || x < left || x > left + width || y < top || y > top + height) continue;
    if (width * height >= area) continue;
    picked = candidate;
    area = width * height;
  }
  if (!picked) return;
  const {key, row, ...result} = picked;
  const marks = key === "marks" ? new Map([[picked.trackId, row]]) : [row];
  return {...result, frame: {...frame, [key]: marks}};
}

/** Mount the live overlay and notify the monitor after painting or hiding it. */
export function mountVideoOverlay(video, canvas, options, toggle, onFrame, changeToggle, onInspect, frameToggles = {}) {
  const ctx = canvas.getContext("2d");
  const frameCallbacks = typeof video.requestVideoFrameCallback === "function";
  let evidence;
  let phrases = [];
  let lookups = frameLookups(evidence, phrases);
  let objectClips;
  let objectTracks;
  let sceneFrame;
  let sceneFrames = [];
  let textFrames = [];
  let interfaceFrames = [];
  let panelFrames = [];
  let cuts = [];
  let sceneCuts = null;
  let inferredCuts = [];
  let changeRows = [];
  let inspectedChangeRows = [];
  let graphicRows = [];
  let geometryLayer = indexFrameAnalysis(), rhythmLayer = indexFrameAnalysis();
  let rgbLayer = indexFrameAnalysis();
  let textureLayer = indexFrameAnalysis();
  let refinedTracks = [];
  const controls = [
    ["edges", frameToggles.edges],
    ["perspective", frameToggles.perspective],
    ["rhythms", frameToggles.rhythm],
  ].filter(([, control]) => control);
  let changesAt = intervalLookup();
  let graphicsAt = regionLookup();
  let pending;
  let presentedMs;
  let waitingForImage = false;
  let currentFrame;
  let inspected;
  let review;
  let activePage;
  let onPage;
  let faceMotion;
  setSeekFrameLookup(video, selectedFaceMotion);

  /** Gate both the overlay and the metadata on the same two switches. */
  function selectedFaceMotion(timeMs, live = false) {
    if (!toggle.checked || !frameToggles.faceMotion?.checked) return;
    const page = faceMotion?.pageAt ? faceMotion.pageAt(timeMs, live) : faceMotion;
    if (live && activePage !== page) {
      activePage = page;
      // Never rebuild the timeline while a canvas is painting or after the source changes.
      queueMicrotask(() => { if (activePage === page) onPage?.(page); });
    }
    return faceMotionAt(page, timeMs);
  }

  /** Keep instant measurements and give reviewed crops a short, shot-local preview. */
  function visibleChanges(at) {
    // FFmpeg timestamps are rounded to milliseconds, while the player uses fractional seconds.
    if (!toggle.checked) return [];
    const time = Math.round(at);
    const graphics = graphicsAt(time);
    if (!changeToggle?.checked) return graphics;
    const changes = previewChangeRegions(changesAt(time)?.regions, inspectedChangeRows,
                                         sceneCuts ?? (cuts.length ? cuts : inferredCuts), time);
    return graphics.concat(changes ?? []);
  }

  /** Resolve one timestamp for the live monitor and the frozen inspector preview. */
  function frameAnalysis(context, width, height, boundaries, stamp) {
    if (!toggle.checked) return {};
    const geometry = frameAnalysisAt(geometryLayer, boundaries, stamp);
    const rhythm = frameToggles.rhythm?.checked ? frameAnalysisAt(rhythmLayer, boundaries, stamp) : null;
    const rgb = frameToggles.rgb?.checked && frameAnalysisAt(rgbLayer, boundaries, stamp);
    const texture = frameToggles.texture?.checked && frameAnalysisAt(textureLayer, boundaries, stamp);
    if (rgb) paintRgbGrid(context, width, height, rgb.rgbGrid);
    if (texture) {
      paintTextureGrid(context, width, height, texture.textureGrid, {showGrid: !rgb});
    }
    const flags = {
      edges: frameToggles.edges?.checked,
      perspective: frameToggles.perspective?.checked,
      rhythm: frameToggles.rhythm?.checked,
    };
    const families = Array.isArray(geometry?.perspectiveFamilies) ? geometry.perspectiveFamilies : [];
    const surfaces = Array.isArray(geometry?.surfaces) ? geometry.surfaces : [];
    paintFrameAnalysis(context, width, height, geometry, rhythm, flags);
    const early = refinedTracksAt(refinedTracks, Math.round(stamp));
    drawRefinedTracks(context, early, width, height);
    return {
      refinedTrackCount: early.length,
      refinedTracks: early,
      edgeCount: flags.edges ? geometry?.edges?.length : 0,
      perspectiveCount: flags.perspective ? geometry?.vanishingPoints?.length : 0,
      familyCount: flags.perspective ? families.length : 0,
      perspectiveConfirmations: (flags.perspective ? families.filter(row => row?.confirmation).length : 0)
        + (flags.edges ? surfaces.filter(row => row?.confirmation).length : 0),
      cornerCount: flags.perspective ? geometry?.corners?.length : 0,
      blockCount: flags.edges ? geometry?.interfaceBlocks?.length : 0,
      surfaces: flags.edges ? surfaces : undefined,
      guideCount: flags.edges || flags.perspective ? geometry?.guideLinks?.length : 0,
      rhythmCount: flags.rhythm ? rhythm?.rhythms?.length : 0,
      rhythms: flags.rhythm ? rhythm?.rhythms : undefined,
      rhythmTimeMs: flags.rhythm ? rhythm?.timeMs : undefined,
      objectMotion: flags.perspective ? geometry?.objectMotion : undefined,
      geometryTimeMs: flags.perspective ? geometry?.timeMs : undefined,
      cameraMotion: geometry?.cameraMotion,
    };
  }

  /** Share the exact painted evidence between the dock and the monitor hit target. */
  function presentFrame(frame) {
    currentFrame = frame;
    onFrame?.(frame);
  }

  /** Redraw when the media clock, monitor dimensions or technical layers change. */
  function paint(time = video.currentTime) {
    const width = video.clientWidth;
    const height = video.clientHeight;
    if (canvas.hidden || !video.videoWidth || width < 80 || !height) return;
    const ratio = window.devicePixelRatio || 1;
    const pixelsWide = Math.round(width * ratio);
    const pixelsHigh = Math.round(height * ratio);
    if (canvas.width !== pixelsWide || canvas.height !== pixelsHigh) {
      canvas.width = pixelsWide;
      canvas.height = pixelsHigh;
    }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    // A pause or late page can occur across a cut. Use a single presented clock for the
    // contour, the coarse face ID and its label, even if the player clock has advanced.
    const followFrame = faceMotion && frameToggles.faceMotion?.checked && presentedMs !== undefined;
    const timeMs = followFrame ? presentedMs : time * 1000;
    const [left, top, imageWidth, imageHeight] = imageBounds(video, width, height);
    const selected = sceneFrame && video.paused && Math.abs(timeMs - sceneFrame.timeMs) < 120 ? sceneFrame : null;
    ctx.translate(left, top);
    const boundaries = sceneCuts ?? (cuts.length ? cuts : inferredCuts);
    const structuralDetails = review?.mode === "selection" ? {} :
      frameAnalysis(ctx, imageWidth, imageHeight, boundaries, timeMs);
    const contours = video.seeking || waitingForImage ? undefined : selectedFaceMotion(timeMs, true);
    const layer = reviewFrame(review, timeMs, contours, inspected);
    if (layer.solo) {
      const phrase = paintIsolated(ctx, layer, imageWidth, imageHeight, timeMs, phrases);
      if (phrase) drawCaption(ctx, phrase, null, imageWidth, imageHeight, null, []);
      const suppressed = paintMeasuredMarks(ctx, layer, imageWidth, imageHeight, [], phrase);
      presentFrame({timeMs, shot: shotAtTime(boundaries, timeMs), observations: layer.points, suppressed,
        faceMotion: layer.contours, phrase,
        faces: [], marks: new Map(), speakingFaces: [], panels: [], changes: [], graphics: [],
        objects: layer.points.filter(point => point.kind === "object"),
        text: layer.points.filter(point => point.kind === "text")});
    } else paintTechnicalFrame(ctx, evidence, phrases, sceneFrames, boundaries, timeMs,
                        contours ? imageWidth : Math.round(imageWidth), contours ? imageHeight : Math.round(imageHeight),
                        selected, textFrames, lookups,
                        frame => presentFrame({...frame, ...structuralDetails}),
                        panelFrames, objectTracks, visibleChanges(timeMs), layer.contours, review ? layer : undefined);
    if (!inspected?.sampleId && Array.isArray(inspected?.box) && Math.round(timeMs) === inspected.timeMs) {
      const [x, y, w, h] = inspected.box;
      ctx.strokeStyle = FRAME_COLORS[inspected.kind] ?? SPEAKING;
      ctx.lineWidth = 3;
      ctx.strokeRect(x * imageWidth, y * imageHeight, w * imageWidth, h * imageHeight);
    }
  }

  function schedule(once = false) {
    if (pending !== undefined || canvas.hidden || video.ended) return;
    if (video.paused && !(once === true && frameCallbacks && faceMotion)) return;
    if (frameCallbacks) {
      pending = video.requestVideoFrameCallback((_, frame) => tick(frame.mediaTime));
    } else {
      pending = requestAnimationFrame(() => tick(video.currentTime));
    }
  }

  /** Advance from the native presentation clock, or the ordinary player clock on older hosts. */
  function tick(time) {
    pending = undefined;
    if (video.seeking) return;
    // Ignore queued frames from before a seek, or throttled callbacks from a hidden view.
    const stale = waitingForImage ? !matchesSeekFrame(video, video.currentTime, time)
      : Math.abs(time - video.currentTime) > .1;
    if (stale) {
      presentedMs = undefined;
      paint();
      schedule(true);
      return;
    }
    waitingForImage = false;
    if (frameCallbacks) presentedMs = Math.round(time * 1000);
    paint(time);
    // A paused decoder can deliver one more presentation after the seeked event.
    // Native callbacks sleep between frames. Never poll a paused video with animation frames.
    schedule(true);
  }

  function cancel() {
    if (pending === undefined) return;
    if (frameCallbacks) video.cancelVideoFrameCallback(pending);
    else cancelAnimationFrame(pending);
    pending = undefined;
  }

  /** Synchronize controls and drawing after any evidence or visibility change. */
  function update() {
    const hasVisualData = evidence?.timeline?.frames?.length || sceneFrame || sceneFrames.length || objectTracks?.rows.length ||
      textFrames.length || panelFrames.length || changeRows.length || graphicRows.length ||
      geometryLayer.samples.length || rhythmLayer.samples.length || refinedTracks.length || faceMotion;
    const available = Boolean(ctx && hasVisualData && video.videoWidth);
    options.hidden = !available;
    if (frameToggles.faceMotion) frameToggles.faceMotion.disabled = !toggle.checked;
    if (changeToggle) {
      changeToggle.closest("label").hidden = !available || !changeRows.length;
      changeToggle.disabled = !toggle.checked;
    }
    for (const [key, control] of controls) {
      const {samples} = key === "rhythms" ? rhythmLayer : geometryLayer;
      const hasMatches = sample => key === "perspective"
        ? sample.vanishingPoints?.length || sample.corners?.length
        : sample[key]?.length || (key === "edges" && sample.interfaceBlocks?.length);
      control.closest("label").hidden = !available || !samples.some(hasMatches);
      control.disabled = !toggle.checked;
    }
    for (const [control, layer] of [[frameToggles.rgb, rgbLayer], [frameToggles.texture, textureLayer]]) {
      if (!control) continue;
      control.closest("label").hidden = !available || !layer.samples.length;
      control.disabled = !toggle.checked;
    }
    canvas.hidden = !available || !toggle.checked;
    if (canvas.hidden) {
      cancel();
      presentedMs = undefined;
      waitingForImage = false;
      presentFrame(null);
    }
    else {
      paint();
      schedule();
    }
  }

  // Native media controls keep the lower player strip. Every visual mark also has a keyboard-accessible frame row.
  if (onInspect) video.addEventListener("click", event => {
    if (!event.detail || event.defaultPrevented || !currentFrame || canvas.hidden || video.seeking) return;
    const rect = video.getBoundingClientRect();
    const y = event.clientY - rect.top;
    if (video.controls && y > rect.height - 50) return;
    const [left, top, width, height] = imageBounds(video, rect.width, rect.height);
    const xRatio = (event.clientX - rect.left - left) / width;
    const yRatio = (y - top) / height;
    if (!Number.isFinite(xRatio + yRatio) || xRatio < 0 || xRatio > 1 || yRatio < 0 || yRatio > 1) return;
    const samples = marksInside(currentFrame.observations ?? [], xRatio, yRatio);
    if (samples.length) {
      event.preventDefault();
      onInspect(samples[0].kind, currentFrame, {samples: [samples[0]]});
      return;
    }
    const mark = frameMarkAt(currentFrame, xRatio, yRatio);
    if (!mark) return;
    event.preventDefault();
    onInspect(mark.kind, currentFrame, mark);
  });
  toggle.addEventListener("change", update);
  frameToggles.faceMotion?.addEventListener("change", update);
  /** Drop the previous image clock before seeking, even if the new page is already cached. */
  function resetClock() {
    cancel();
    presentedMs = undefined;
    waitingForImage = false;
  }
  video.addEventListener("emptied", resetClock);
  video.addEventListener("seeking", () => {
    resetClock();
    // WebKit may report seeked with the old pixels still visible. Do not draw a new face on them.
    waitingForImage = Boolean(faceMotion && !canvas.hidden && frameCallbacks && video.paused &&
      "webkitPresentationMode" in video && video.currentSrc.startsWith("blob:"));
    if (faceMotion) paint();
    schedule(true);
  });
  changeToggle?.addEventListener("change", update);
  const analysisControls = controls.map(([, control]) => control);
  if (frameToggles.rgb) analysisControls.push(frameToggles.rgb);
  if (frameToggles.texture) analysisControls.push(frameToggles.texture);
  for (const control of analysisControls) {
    control.addEventListener("change", update);
    const label = control.closest("label");
    label.addEventListener("focusin", () => label.removeAttribute("data-hint-dismissed"));
  }
  for (const event of ["loadedmetadata", "emptied", "error"]) video.addEventListener(event, update);
  video.addEventListener("play", schedule);
  video.addEventListener("timeupdate", () => {
    if (!faceMotion || !frameCallbacks || video.seeking || canvas.hidden) return;
    if (presentedMs !== undefined && Math.abs(video.currentTime * 1000 - presentedMs) <= 100) return;
    presentedMs = undefined;
    paint();
  });
  for (const event of ["seeked", "pause", "ended"]) {
    video.addEventListener(event, () => {
      // A hidden WKWebView can finish decoding and pause before delivering a frame callback.
      // In this case the settled media clock is the only available timestamp.
      if (event === "pause" && !video.seeking && video.readyState >= 2) waitingForImage = false;
      paint();
      if (video.ended || (video.paused && !frameCallbacks)) cancel();
      else schedule(true);
    });
  }
  new ResizeObserver(() => paint()).observe(video);

  return {
    /** The interactive monitor owns filters separately from the exported video. */
    review(next) { review = next; paint(); },
    /** Draw the pin only beside its measured time, leaving the exported overlays untouched. */
    setInspection(target) { inspected = target; paint(); },
    /** Install or clear the opt-in interval independently of normal analysis updates. */
    setFaceMotion(report) {
      faceMotion = report;
      if (!report) waitingForImage = false;
      if (!report && activePage) {
        activePage = undefined;
        queueMicrotask(() => { if (!faceMotion) onPage?.(null); });
      }
      update();
    },
    /** Expose only the currently decoded contour window to the point tracks. */
    watchPage(callback) { onPage = callback; },
    exportBody(source, toneMap = false) {
      if (!video.videoWidth || !Number.isFinite(video.duration)) {
        throw new Error(uiText("Дождись загрузки предпросмотра."));
      }
      const [, , width, height] = imageBounds(video, video.clientWidth, video.clientHeight);
      const lastCue = phrases.reduce((end, cue) => Math.max(end, cue.endMs), 0);
      const duration = Math.max(lastCue, Math.round(video.duration * 1000));
      const plan = previewExportPlan(ctx, evidence, phrases, sceneFrames, sceneCuts ?? (cuts.length ? cuts : inferredCuts),
                                     Math.round(width), Math.round(height), duration, textFrames, panelFrames, objectClips,
                                     toggle.checked ? graphicRows.concat(changeToggle?.checked ? changeRows : []) : []);
      if (toneMap === true) plan.toneMap = true;
      return packMedia(source, plan);
    },
    /** Use the monitor renderer on a frozen source frame and return its nearby UI geometry. */
    paintSnapshot(context, width, height, stamp) {
      const boundaries = sceneCuts ?? (cuts.length ? cuts : inferredCuts);
      frameAnalysis(context, width, height, boundaries, stamp);
      paintTechnicalFrame(context, evidence, phrases, sceneFrames, boundaries, stamp, width, height,
                          null, textFrames, lookups, undefined, panelFrames, objectTracks, visibleChanges(stamp),
                          selectedFaceMotion(stamp));
      const rows = sceneFrameAt(interfaceFrames, boundaries, stamp)?.interfaces ??
        sceneFrameAt(panelFrames, boundaries, stamp, PANEL_RADIUS_MS)?.interfaces ?? [];
      return rows.filter(panel => panel.panelType !== "graphic-ui").map(panel => {
        if (panel.elements?.length || !Number.isInteger(panel.readingTimeMs)) return panel;
        const index = after(interfaceFrames, panel.readingTimeMs, frame => frame.timeMs) - 1;
        const reading = interfaceFrames[index];
        if (reading?.timeMs !== panel.readingTimeMs) return panel;
        const prior = reading.interfaces.find(row => row.elements?.length &&
          coveredByPanel(row.box, [panel], .98) && coveredByPanel(panel.box, [row], .98));
        return prior ? {...panel, elements: prior.elements, connections: prior.connections} : panel;
      });
    },
    /** Index the latest independent geometry and rhythm evidence without remounting the monitor. */
    setFrameAnalysis(geometry, rhythm) {
      geometryLayer = indexFrameAnalysis(geometry);
      rhythmLayer = indexFrameAnalysis(rhythm);
      const rgbSamples = [];
      const textureSamples = [];
      for (const sample of geometryLayer.samples) {
        const rgbGrid = prepareRgbGrid(sample);
        if (rgbGrid.length) rgbSamples.push({timeMs: sample.timeMs, rgbGrid});
        const textureGrid = prepareTextureGrid(sample);
        if (textureGrid) textureSamples.push({timeMs: sample.timeMs, textureGrid});
      }
      rgbLayer = {...geometryLayer, samples: rgbSamples};
      textureLayer = {...geometryLayer, samples: textureSamples};
      update();
    },
    setSceneData(data) {
      const samples = data?.frames ?? [];
      changeRows = (data?.frameChanges?.rows ?? []).filter(row => Array.isArray(row?.regions) && row.regions.length);
      inspectedChangeRows = changeRows.flatMap(row => row.regions.filter(region => region.recognition)
        .map(region => ({startMs: region.recognition.sampleTimeMs ?? row.startMs,
                        endMs: region.recognition.verifiedUntilMs, regions: [region]})))
        .sort((first, second) => first.startMs - second.startMs);
      changesAt = intervalLookup(changeRows);
      graphicRows = (data?.frameChanges?.graphicRows ?? []).filter(row => Array.isArray(row?.regions) && row.regions.length);
      graphicsAt = regionLookup(graphicRows);
      sceneFrames = samples.filter(frame => frame.objectChecked !== false);
      textFrames = samples.filter(frame => frame.text?.length);
      interfaceFrames = samples.filter(frame => frame.interfaces?.length);
      panelFrames = samples.filter(frame => frame.panelChecked ||
        frame.interfaces?.some(panel => ["mobile-ui", "ui", "graphic-ui"].includes(panel?.panelType)));
      sceneCuts = data?.shotStartsMs ?? null;
      inferredCuts = sceneCuts === null ? samples.filter((frame, index) => index && frame.shot !== samples[index - 1].shot)
                                                .map(frame => frame.timeMs) : [];
      update();
    },
    setSceneFrame(frame) {
      sceneFrame = frame;
      update();
    },
    /** Replace the monitor data and reuse the object index across speech-only edits. */
    setData(nextEvidence, nextPhrases, nextObjectClips, refinement) {
      refinedTracks = Array.isArray(refinement?.tracks) ? refinement.tracks.slice(0, 48).filter(track =>
        track && Array.isArray(track.samples) && Number.isFinite(track.visibleFromMs) &&
        Number.isFinite(track.firstObservedMs)) : [];
      if (objectClips !== nextObjectClips) {
        objectClips = nextObjectClips;
        objectTracks = indexObjectTracks(objectClips);
      }
      evidence = nextEvidence;
      phrases = nextPhrases;
      lookups = frameLookups(evidence, phrases);
      cuts = (evidence?.editorTimeline?.shots ?? []).map(shot => shot.startMs).sort((a, b) => a - b);
      update();
    },
  };
}
