import {gazeLabel, paintFaceMotion} from "./face-motion-overlay.js";
import {firstSample, observationAt} from "./editor-observations.js";
import {uiText} from "./i18n.js";

/** Estimate only the on-screen guide between two successive positive checks of one track. */
function objectGuides(bridges, time, visible) {
  if (!bridges?.length) return [];
  const segment = bridges[firstSample(bridges, time) - 1];
  const guides = [];
  for (const [start, end] of segment?.pairs ?? []) {
    if (time >= end.timeMs || !visible(start.trackKey)) continue;
    const fraction = (time - start.timeMs) / (end.timeMs - start.timeMs);
    const box = start.box.map((value, i) => value + (end.box[i] - value) * fraction);
    guides.push({box, ink:start.ink, trackKey:start.trackKey, label:"≈ " + start.label, kind:"guide"});
  }
  return guides;
}

/** Match evidence on the playback clock without retaining older contour pages. */
export function reviewFrame(view, stamp, contours, pin) {
  if (!view) return {contours};
  const {index, hidden, mode, objects} = view;
  const solo = mode === "selection";
  const visible = key => !hidden.has(key) && (!solo || key === pin?.trackKey);
  const points = [];
  for (const point of index.byTime.get(Math.round(stamp)) ?? []) {
    if (point.kind === "face" || !visible(point.trackKey)) continue;
    if (point.kind !== "object" || objects) points.push(point);
  }
  let filtered;
  if (contours) {
    const faces = [];
    for (const face of contours.faces) {
      const key = "face/" + face.trackId;
      if (!visible(key)) continue;
      faces.push(face);
      // Coordinates and label must come from the same presented contour frame.
      const mark = observationAt(index.tracks.get(key), contours.timeMs ?? stamp);
      if (mark) points.push(mark);
    }
    filtered = {...contours, faces};
  }
  const structure = index.structure;
  const showStructure = structure && visible(structure.key) && (view.uiOnly || pin?.trackKey === structure.key);
  const layout = showStructure ? observationAt(structure, stamp) : undefined;
  const guides = objects && !view.uiOnly ? objectGuides(index.bridges, Math.round(stamp), visible) : [];
  return {points, guides, contours: filtered, solo, pin, layout};
}

/** Draw a wireframe over the source. Dashes distinguish proposed controls from measured blocks. */
function paintStructure(ctx, shapes, width, height) {
  ctx.save();
  ctx.lineJoin = "round";
  for (const {box: [x,y,w,h], candidate} of shapes) {
    ctx.setLineDash(candidate ? [4, 3] : []);
    ctx.lineWidth = 3;
    ctx.strokeStyle = "#0c172ccc";
    ctx.strokeRect(x * width, y * height, w * width, h * height);
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = candidate ? "#ffc56e" : "#74eedb";
    ctx.strokeRect(x * width, y * height, w * width, h * height);
  }
  ctx.restore();
}

/** Use only unambiguous overlap in this frame. Neither tracker owns the other's IDs. */
export function contourFaceLabels(faces, contours) {
  const labels = new Map();
  if (!contours?.length || !faces.length) return labels;
  const seen = new Set();
  for (const {trackId, box: [x,y,w,h]} of contours) {
    let candidate;
    for (const [track,left,top,width,height, , id = track] of faces) {
      const dx = Math.min(x+w, left+width) - Math.max(x, left);
      const dy = Math.min(y+h, top+height) - Math.max(y, top);
      if (dx <= 0 || dy <= 0 || dx*dy < .5 * (w*h + width*height - dx*dy)) continue;
      if (seen.has(id)) labels.delete(id);
      else {
        seen.add(id);
        if (candidate === undefined) labels.set(id, trackId);
      }
      if (candidate !== undefined) labels.delete(candidate);
      candidate = id;
    }
  }
  const result = new Map();
  for (const [face, track] of labels) result.set(track, uiText`Лицо ${face}`);
  return result;
}

/** Reserve detected text, faces and subtitle space before placing short external labels. */
export function paintMeasuredMarks(ctx, view, width, height, faces, phrase) {
  const {contours, pin} = view;
  // Estimated guides are visual only. They have no sample ID, hit target or graph entry.
  const points = view.guides?.length ? view.points.concat(view.guides) : view.points;
  if (view.layout) paintStructure(ctx, view.layout.shapes, width, height);
  if (!points.length) return 0;
  const reserved = faces.map(hit => hit.slice(1, 5));
  const boxes = points.map(p => p.box);
  const faceLabels = contourFaceLabels(faces, contours?.faces);
  for (const face of contours?.faces ?? []) reserved.push(face.box);
  const occupied = [...reserved, ...boxes].map(([x,y,w,h]) => [x*width,y*height,w*width,h*height]);
  if (phrase) occupied.push([0, height * .73, width, height * .27]);
  ctx.save();
  const font = Math.min(16, Math.max(11, width / 65));
  const h = font + 7;
  ctx.font = "600 " + font + "px system-ui";
  ctx.textBaseline = "middle";
  let hidden = 0;
  // Label priority must not reorder the focusable list on selection.
  const order = [...points].sort((a,b) => Number(b.trackKey === pin?.trackKey) - Number(a.trackKey === pin?.trackKey));
  for (const point of order) {
    const {box, ink, kind} = point;
    const [u,v,bw,bh] = box;
    const x = u * width, y = v * height, w = bw * width, bhPx = bh * height;
    const selected = point.trackKey === pin?.trackKey;
    if (kind !== "face") {
      ctx.strokeStyle = ink;
      ctx.lineWidth = selected ? 2.6 : 1.45;
      ctx.setLineDash(kind === "guide" ? [8, 4] : kind === "text" ? [4, 2] : []);
      ctx.strokeRect(x, y, w, bhPx);
    }
    let text = point.label;
    if (kind === "face" && faceLabels.has(point.contourId)) {
      text = faceLabels.get(point.contourId) + " · " + text;
    }
    if (kind === "face" && w > 110) {
      const face = contours.faces.find(f => f.trackId === point.contourId);
      text += " · " + gazeLabel(face);
    }
    if (kind === "text" && !selected) continue;
    if (text.length > 28) text = text.slice(0, 26) + "…";
    const tw = Math.ceil(ctx.measureText(text).width + 12);
    const left = Math.min(width - tw, Math.max(0, x));
    const slots = [[left, y-h-3], [left, y+bhPx+3], [x+w+3, y], [x-tw-3, y]];
    const free = slots.find(([l,t]) => l >= 0 && t >= 0 && l+tw <= width && t+h <= height &&
      !occupied.some(([a,b,c,d]) => a+c > l && a < l+tw && b+d > t && b < t+h));
    if (!free) { hidden++; continue; }
    const [l,t] = free;
    occupied.push([l,t,tw,h]);
    ctx.fillStyle = "#0b1722";
    ctx.fillRect(l,t,tw,h);
    ctx.fillStyle = ink;
    ctx.fillText(text, l+6, t+h/2);
  }
  ctx.restore();
  return hidden;
}

/** Render only the pinned entity. Never reuse an old bounding box after a seek. */
export function paintIsolated(ctx, view, width, height, timeMs, phrases) {
  const {pin, contours} = view;
  if (contours?.faces.length) paintFaceMotion(ctx, contours, width, height);
  if (pin?.kind === "speech" && pin.startMs <= timeMs && timeMs < pin.endMs) {
    const cue = phrases.find(item => item.startMs === pin.startMs);
    if (cue) return cue;
  }
}
